"""Logging configuration: env-driven level, UTC timestamps, request-id injection.

Covers src.core.logging (formatters, filter, level resolution, stable file
name, the root bridge into the file, the data-URL filter).
"""

import io
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.logging import (
    FILE_LOG_FORMAT,
    LOG_FILE_NAME,
    CustomFormatter,
    DataUrlFilter,
    RequestIdFilter,
    configure_logger,
    resolve_log_level,
    utc_formatter,
)


@pytest.fixture
def restore_logging():
    """Re-apply the default logging configuration after level-mutating tests."""
    yield
    os.environ.pop("ERUDI_LOG_LEVEL", None)
    configure_logger()


def _make_record(
    level: int = logging.INFO,
    msg: str = "hello",
    pathname: str = "/Users/dev/Work/erudi/backend/src/core/api.py",
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="erudi",
        level=level,
        pathname=pathname,
        lineno=42,
        msg=msg,
        args=(),
        exc_info=None,
    )
    record.request_id = "-"
    return record


# ---------------------------------------------------------------------------
# Level resolution (ERUDI_LOG_LEVEL)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resolve_log_level_accepts_valid_names_case_insensitively():
    assert resolve_log_level("DEBUG") == logging.DEBUG
    assert resolve_log_level("warning") == logging.WARNING
    assert resolve_log_level(" error ") == logging.ERROR


@pytest.mark.unit
def test_resolve_log_level_invalid_value_falls_back_to_info():
    assert resolve_log_level("VERBOSE") == logging.INFO
    assert resolve_log_level("123abc") == logging.INFO


@pytest.mark.unit
def test_configure_logger_default_level_is_info(restore_logging):
    os.environ.pop("ERUDI_LOG_LEVEL", None)
    lg = configure_logger()
    assert lg.level == logging.INFO
    assert lg.handlers
    assert all(handler.level == logging.INFO for handler in lg.handlers)


@pytest.mark.unit
def test_configure_logger_respects_env_level(monkeypatch, restore_logging):
    monkeypatch.setenv("ERUDI_LOG_LEVEL", "DEBUG")
    lg = configure_logger()
    assert lg.level == logging.DEBUG
    assert all(handler.level == logging.DEBUG for handler in lg.handlers)


# ---------------------------------------------------------------------------
# Formatters: UTC ISO-8601 with milliseconds, Z suffix
# ---------------------------------------------------------------------------


# A fixed instant and its UTC rendering: on a host whose local time is not
# UTC, a formatter left on local time renders another hour.
_CREATED = 1751447732.0
_UTC_STAMP = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(_CREATED)) + ".123Z"


def _stamped_record(**kwargs) -> logging.LogRecord:
    record = _make_record(**kwargs)
    record.created = _CREATED
    record.msecs = 123.0
    record.request_id = "be-12345678"
    return record


@pytest.mark.unit
def test_file_formatter_emits_utc_z_timestamp_with_ms_and_the_request_id():
    out = utc_formatter(FILE_LOG_FORMAT).format(_stamped_record())
    assert _UTC_STAMP in out
    assert "[be-12345678]" in out


@pytest.mark.unit
def test_console_formatter_shape_and_untouched_pathname():
    record = _stamped_record(pathname="/Users/dev/Work/erudi/backend/src/core/api.py")
    original = record.pathname
    out = CustomFormatter().format(record)
    assert _UTC_STAMP in out
    assert "[be-12345678]" in out
    assert record.pathname == original
    assert "backend/src/core/api.py" in out


# ---------------------------------------------------------------------------
# Request-id filter and formatter tag
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_request_id_filter_injects_dash_outside_requests():
    record = logging.LogRecord("erudi", logging.INFO, __file__, 1, "msg", (), None)
    assert RequestIdFilter().filter(record) is True
    assert record.request_id == "-"


# ---------------------------------------------------------------------------
# File handler: stable name + rotation preserved
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_log_file_name_is_stable_with_rotation(restore_logging):
    lg = configure_logger()
    file_handlers = [h for h in lg.handlers if isinstance(h, RotatingFileHandler)]
    assert len(file_handlers) == 1
    handler = file_handlers[0]
    assert Path(handler.baseFilename).name == LOG_FILE_NAME == "backend.log"
    assert handler.maxBytes == 10 * 1024 * 1024
    assert handler.backupCount == 10


# ---------------------------------------------------------------------------
# Third-party silences
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_noisy_third_party_loggers_are_silenced():
    for name in ("httpx", "httpcore", "httpx2", "httpcore2", "huggingface_hub", "uvicorn.access"):
        assert logging.getLogger(name).level >= logging.WARNING


# ---------------------------------------------------------------------------
# Another library's records reach backend.log (root bridge)
# ---------------------------------------------------------------------------


@pytest.fixture
def log_file(tmp_path, monkeypatch, restore_logging):
    """Reconfigure the app logger onto a throwaway backend.log and yield it.

    ``restore_logging`` puts the real configuration back afterwards, bridge
    included, so no other test inherits this file.
    """
    monkeypatch.setattr(
        "src.core.logging.ensure_runtime_paths_initialized",
        lambda: SimpleNamespace(log_dir=tmp_path),
    )
    configure_logger()
    yield tmp_path / LOG_FILE_NAME


def _flush_handlers():
    for handler in logging.getLogger("erudi").handlers + logging.getLogger().handlers:
        handler.flush()


@pytest.mark.unit
def test_a_library_error_reaches_the_file(log_file):
    """pgserver dumps the whole postgres log at ERROR when a start fails. It
    logs to its own name, which carries no handler: until the root bridge,
    that record -- the only account of why the database did not come up --
    reached stderr and nothing else."""
    logging.getLogger("pgserver").error(
        "Failed to start server. postgres said: FATAL data:image/png;base64,Tm90ZSBpcyBub3Q="
    )
    _flush_handlers()

    written = log_file.read_text(encoding="utf-8")
    assert written.count("Failed to start server") == 1
    assert "[ERROR]" in written
    assert "pgserver" in written
    # The file handler's data-URL filter runs on a bridged record too (#760).
    assert "Tm90" not in written
    assert "data:image/png;base64,<16 chars>" in written


@pytest.mark.unit
def test_an_app_record_still_lands_exactly_once(log_file):
    """The app logger propagates to root, where the bridge now sits: without
    the name check, every Erudi record would be written to the file twice."""
    logging.getLogger("erudi").error("a single record")
    logging.getLogger("erudi.domains.llms").error("a single child record")
    _flush_handlers()

    written = log_file.read_text(encoding="utf-8")
    assert written.count("a single record") == 1
    assert written.count("a single child record") == 1


@pytest.mark.unit
def test_a_library_info_line_is_not_kept(log_file):
    """A library's INFO says nothing about a defect, is never shown on the
    Diagnostics page, and would shorten the history rotation keeps."""
    logging.getLogger("alembic.runtime.migration").info("Running upgrade abc -> def")
    _flush_handlers()

    assert "Running upgrade" not in log_file.read_text(encoding="utf-8")


@pytest.mark.unit
def test_nothing_new_reaches_stdout(log_file):
    """Stdout is the launcher's JSON event channel that the Electron main
    process parses: only the file handler is bridged, never the console one.

    Asserted on the console handler's own stream rather than through pytest's
    capture, which owns stdout during a test and would answer for itself.
    """
    console = next(
        h
        for h in logging.getLogger("erudi").handlers
        if isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
    )
    console.stream = io.StringIO()

    logging.getLogger("erudi").warning("an erudi line")  # proves the stream IS live
    logging.getLogger("pgserver").error("a library line")
    _flush_handlers()

    on_stdout = console.stream.getvalue()
    assert "an erudi line" in on_stdout
    assert "a library line" not in on_stdout
    # ...and the library line did reach the file, so this is not a silence.
    assert "a library line" in log_file.read_text(encoding="utf-8")
    # Nothing on the root logger writes to a console either.
    for handler in logging.getLogger().handlers:
        assert not (
            isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, RotatingFileHandler)
            and getattr(handler, "stream", None) in (sys.stdout, sys.stderr)
        ), handler


@pytest.mark.unit
def test_the_bridge_is_attached_once(log_file):
    from src.core.logging import RootFileBridge

    configure_logger()
    configure_logger()

    bridges = [h for h in logging.getLogger().handlers if isinstance(h, RootFileBridge)]
    assert len(bridges) == 1


@pytest.mark.unit
def test_a_multi_line_library_record_parses_as_one_record(log_file):
    """pgserver's failure record embeds the postmaster's whole log. The
    Diagnostics reader must read that as ONE record with its continuation
    lines -- like a traceback -- and no inner line may pass for a header of
    its own."""
    from src.domains.diagnostics import log_reader

    logging.getLogger("pgserver").error(
        "Failed to start server. Showing contents of postgres server log:\n"
        "LOG:  database system was not properly shut down\n"
        "FATAL:  could not write to file: No space left on device\n"
        "[ERROR] not a header either"
    )
    _flush_handlers()

    records = log_reader.parse_records(log_reader.read_tail(log_file))

    matching = [r for r in records if "Failed to start server" in r["message"]]
    assert len(matching) == 1, [r["message"] for r in records]
    record = matching[0]
    assert record["level"] == "ERROR"
    # The header names the library, in the shape RECORD_RE expects.
    assert "- pgserver - " in log_file.read_text(encoding="utf-8")
    assert "No space left on device" in record["message"]
    assert "[ERROR] not a header either" in record["message"]
    # ...and the inner lines invented no records of their own.
    assert not [r for r in records if r["message"].startswith("not a header either")]


@pytest.mark.unit
def test_a_recovered_start_keeps_pgserver_timeout_off_the_error_list(log_file, monkeypatch):
    """After a hard kill, pgserver logs its pg_ctl timeout at ERROR and the
    crash-recovery second chance then completes the start. The record stays
    in the file, at INFO under the app's name, and the Diagnostics reader --
    the page's error list and badge -- does not return it."""
    import subprocess

    from src.domains.diagnostics import log_reader
    from src.launcher import postgres_runtime

    sentinel = object()
    calls = {"n": 0}

    def fake_get_server(path):
        calls["n"] += 1
        if calls["n"] == 1:
            logging.getLogger("pgserver").error(
                "Timeout starting server.\n"
                f"Showing contents of postgres server log ({log_file.parent / 'log'}) below:\n"
                "LOG:  database system was not properly shut down; automatic recovery in progress"
            )
            raise subprocess.TimeoutExpired(
                cmd=["pg_ctl", "-D", str(log_file.parent), "start"], timeout=10
            )
        return sentinel

    monkeypatch.setattr(postgres_runtime.pgserver, "get_server", fake_get_server)
    monkeypatch.setattr(postgres_runtime, "_wait_for_postmaster_ready", lambda d, s: True)

    assert postgres_runtime._get_server_with_recovery(log_file.parent) is sentinel
    _flush_handlers()

    written = log_file.read_text(encoding="utf-8")
    assert written.count("Timeout starting server") == 1
    (line,) = [ln for ln in written.splitlines() if "Timeout starting server" in ln]
    assert line.startswith("[INFO]")
    assert "- erudi - " in line
    listed = log_reader.recent_errors(log_file, limit=200)
    assert not [
        r
        for r in listed
        if "Timeout starting server" in r["message"] or "automatic recovery" in r["message"]
    ]
    # pg_ctl's command line, and with it the data dir, stays off the list too.
    assert not [r for r in listed if str(log_file.parent) in r["message"]]


@pytest.mark.unit
def test_hf_hub_token_advice_is_written_at_info(log_file):
    """The Hub sends its "set a HF_TOKEN" advice in an X-HF-Warning response
    header, and huggingface_hub logs it at WARNING under
    huggingface_hub.utils._http. That text says nothing wrong about the app,
    so the bridge writes it at INFO -- in the file, off the error list."""
    import httpx2
    from huggingface_hub.utils._http import _warn_on_warning_headers

    _warn_on_warning_headers(
        httpx2.Response(
            200,
            headers={"X-HF-Warning": "erudi-test-token-advice; Please set a HF_TOKEN"},
        )
    )
    _flush_handlers()

    written = log_file.read_text(encoding="utf-8")
    (line,) = [ln for ln in written.splitlines() if "Please set a HF_TOKEN" in ln]
    assert line.startswith("[INFO]")

    from src.domains.diagnostics import log_reader

    listed = log_reader.recent_errors(log_file, limit=200)
    assert not [r for r in listed if "Please set a HF_TOKEN" in r["message"]]


@pytest.mark.unit
def test_hf_hub_http_errors_keep_their_level(log_file):
    """Only the Hub's server-sent advice, matched by logger AND function name,
    is demoted -- an HTTP failure or a retry from the same logger, from any
    other function, must still show up as a warning on the Diagnostics page."""
    logging.getLogger("huggingface_hub.utils._http").warning(
        "HTTP Error 500 thrown while requesting GET https://huggingface.co/x"
    )
    _flush_handlers()

    written = log_file.read_text(encoding="utf-8")
    (line,) = [ln for ln in written.splitlines() if "HTTP Error 500" in ln]
    assert line.startswith("[WARNING]")

    from src.domains.diagnostics import log_reader

    listed = log_reader.recent_errors(log_file, limit=200)
    assert [r for r in listed if "HTTP Error 500" in r["message"]]


@pytest.mark.unit
def test_hf_hub_token_advice_respects_target_level(log_file):
    """The demoted copy still goes through the target handler's own level: a
    file handler raised above INFO drops it, exactly as it would drop any
    other INFO record."""
    import httpx2
    from huggingface_hub.utils._http import _warn_on_warning_headers

    file_handler = next(
        h for h in logging.getLogger("erudi").handlers if isinstance(h, RotatingFileHandler)
    )
    file_handler.setLevel(logging.WARNING)

    _warn_on_warning_headers(
        httpx2.Response(
            200,
            headers={"X-HF-Warning": "erudi-test-token-advice-level; Please set a HF_TOKEN"},
        )
    )
    _flush_handlers()

    assert "Please set a HF_TOKEN" not in log_file.read_text(encoding="utf-8")


@pytest.mark.unit
def test_hf_hub_token_advice_does_not_mutate_the_original_record(log_file):
    """Other handlers on root may still see the record: the bridge must build
    a copy for the demoted level, never mutate the record it was handed."""
    import httpx2
    from huggingface_hub.utils._http import _warn_on_warning_headers

    seen = []
    probe = logging.Handler(level=logging.WARNING)
    probe.emit = seen.append
    logging.getLogger().addHandler(probe)
    try:
        _warn_on_warning_headers(
            httpx2.Response(
                200,
                headers={"X-HF-Warning": "erudi-test-no-mutation; Please set a HF_TOKEN"},
            )
        )
    finally:
        logging.getLogger().removeHandler(probe)
    _flush_handlers()

    (record,) = [r for r in seen if "Please set a HF_TOKEN" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert record.levelname == "WARNING"


# ---------------------------------------------------------------------------
# Request-context helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_data_url_filter_reduces_base64_in_message_and_traceback():
    # #760: a failed image decode quotes the data URL back in the exception;
    # base64 never reaches a log line, whichever logger wrote it.
    payload = "Tm90ZSBpcyBub3QgYW4gaW1hZ2U="
    try:
        raise ValueError(f"Failed to load image from data:image/png;base64,{payload}: bad")
    except ValueError:
        exc_info = sys.exc_info()
    record = logging.LogRecord(
        "erudi",
        logging.ERROR,
        __file__,
        1,
        "failed: data:image/png;base64,%s",
        (payload,),
        exc_info,
    )
    record.request_id = "-"
    assert DataUrlFilter().filter(record) is True
    out = utc_formatter(FILE_LOG_FORMAT).format(record)
    assert "Tm90" not in out
    assert out.count("data:image/png;base64,<28 chars>") == 2


@pytest.mark.unit
def test_data_url_filter_leaves_a_malformed_log_call_to_the_handler():
    # `logger.warning("x %s %s", 1)` must not raise out of the filter.
    record = logging.LogRecord("erudi", logging.WARNING, __file__, 1, "x %s %s", (1,), None)
    assert DataUrlFilter().filter(record) is True
    assert record.args == (1,)


@pytest.mark.unit
def test_data_url_filter_is_attached_to_both_handlers(restore_logging):
    lg = configure_logger()
    assert lg.handlers
    for handler in lg.handlers:
        assert any(isinstance(f, DataUrlFilter) for f in handler.filters), handler


@pytest.mark.unit
def test_attach_data_url_filter_covers_uvicorn_handlers():
    from src.core.logging import attach_data_url_filter

    uvicorn_error = logging.getLogger("uvicorn.error")
    handler = logging.StreamHandler(io.StringIO())
    uvicorn_error.addHandler(handler)
    try:
        attach_data_url_filter("uvicorn.error")
        attach_data_url_filter("uvicorn.error")  # once only
        assert [f for f in handler.filters if isinstance(f, DataUrlFilter)] != []
        assert len(handler.filters) == 1
    finally:
        uvicorn_error.removeHandler(handler)
