"""Structured logging configuration with console and file output.

This module provides a centralized logging system with:
- Color-coded console output for development.
- Rotating file handlers to prevent log bloat.
- UTC ISO-8601 timestamps with milliseconds (``Z`` suffix) on both handlers,
  matching the Electron log's ``new Date().toISOString()`` so the two logs
  can be correlated on a single timeline.
- A per-request id (``[be-xxxxxxxx]``) injected into every line via
  ``src.core.request_context`` (set by the request-logging middleware).
- Other libraries' records (``pgserver``, ``alembic``, ``uvicorn.error``,
  ``huggingface_hub``, ...) bridged from the root logger into the same file at
  ``WARNING`` and above, in the same format -- see :class:`RootFileBridge`.
- Log level driven by the ``ERUDI_LOG_LEVEL`` environment variable
  (default ``INFO``; invalid values fall back to ``INFO``).

Log Levels (the rules are in docs/logging.md, "Logging rules"):
    - DEBUG: Internal diagnostics (token generation, model loading steps).
    - INFO: Lifecycle transitions (startup, shutdown, model switched) and the
      expected outcomes of user actions, a 4xx the client asked for included.
    - WARNING: The app recovered or degraded on its own (fallback to CPU, a
      skipped file, an answer without its KB excerpts).
    - ERROR: The operation did not happen (5xx, a dead inference child, a
      failed download or ingestion, a background task that died), always with
      the exception attached.
    - CRITICAL: System failures (database corruption, engine crash).

Log Format:
    Console::

        [INFO]  2026-07-02T09:15:32.123Z [be-1f2e3d4c] - erudi - backend/src/main.py:app:l42 - Server started

    File::

        [INFO] 2026-07-02T09:15:32.123Z [be-1f2e3d4c] - erudi - main.py:42 - Server started

File Management:
    - Logs written to ``backend.log`` in the runtime log directory configured
      by ``src.launcher.runtime_paths`` (typically ``backend/logs`` in dev).
      The filename is stable (no date suffix): a date computed at import time
      froze at the process start, so a process crossing midnight kept writing
      to the previous day's file. Rotation preserves history instead.
    - Rotation: 10 MB max file size, and at the first start of another app
      version (``src.launcher.log_version``, run by ``run.py`` before this
      module is imported), so the live file holds the running version only.
    - Retention: 10 backup files (backend.log.1, backend.log.2, ...).
    - Encoding: UTF-8 for multilingual support.

Example:
    Use the global logger instance::

        from src.core.logging import logger

        logger.debug("Loading model weights...")
        logger.info("Model successfully loaded")
        logger.warning("GPU memory low, reducing batch size")
        logger.error("Failed to load model", exc_info=True)

    Create a custom logger for a specific module::

        from src.core.logging import get_logger

        module_logger = get_logger("erudi.domains.llms")
        module_logger.info("LLM service initialized")

Note:
    The logger is configured as a singleton. Repeated calls to get_logger()
    with the same name will return the existing logger instance. Use
    configure_logger() to force a reconfiguration (e.g. after changing
    ERUDI_LOG_LEVEL in tests).

Warning:
    Never log sensitive data (HF tokens, user prompts, file paths with PII).
    Use structured logging: logger.info("Model loaded", extra={"model_id": 123})
"""

import logging
import os
import re
import sys
import time
import urllib.parse
from logging.handlers import RotatingFileHandler

from src.core.logutils import reduce_record
from src.core.request_context import request_id_var
from src.launcher import ensure_runtime_paths_initialized

# The file name and its history are shared with the launcher, which rolls the
# file over before this module opens it when the app version changed (#576).
from src.launcher.log_version import LOG_BACKUP_COUNT, LOG_FILE_NAME

DEFAULT_LOG_LEVEL = logging.INFO
APP_LOGGER_NAME = "erudi"

# Level at which another library's records are kept. WARNING, not the app's
# own level: a third-party INFO stream (Alembic's per-revision lines, uvicorn's
# startup chatter, huggingface_hub's transfer progress) says nothing about a
# defect, the Diagnostics page shows WARNING and above only, and every INFO
# line written here shortens the history rotation keeps of the records that do
# matter. Deliberately fixed, so ERUDI_LOG_LEVEL=DEBUG makes ERUDI verbose
# without letting a library flood the file the user is about to send.
ROOT_BRIDGE_LEVEL = logging.WARNING

# Records the bridge writes at INFO instead of their own level, matched by
# (logger name, funcName) -- never by message text, since the Hub controls
# that text and could change it at any time. huggingface_hub's
# _warn_on_warning_headers logs a response's X-HF-Warning header at WARNING;
# that header is the Hub's own advice to library users (e.g. "set a
# HF_TOKEN"), addressed at the operator, not a report of anything wrong with
# this app, so it does not belong on the Diagnostics page's error list. Every
# other record from the same logger (HTTP errors, retries, rate limits) keeps
# its level.
_INFO_DEMOTED_LOGGER_FUNCS = (("huggingface_hub.utils._http", "_warn_on_warning_headers"),)

LOG_DATEFMT = "%Y-%m-%dT%H:%M:%S"
# `%(asctime)s.%(msecs)03dZ` + gmtime converter = UTC ISO-8601 with ms.
FILE_LOG_FORMAT = (
    "[%(levelname)s] %(asctime)s.%(msecs)03dZ [%(request_id)s] - %(name)s"
    " - %(filename)s:%(lineno)d - %(message)s"
)
_CONSOLE_BODY = (
    "%(asctime)s.%(msecs)03dZ [%(request_id)s] - %(name)s"
    " - %(short_path)s:%(funcName)s:l%(lineno)d - %(message)s"
)

MAX_LOG_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


# ----------------------------
# Level resolution
# ----------------------------
def resolve_log_level(raw: str | None) -> int:
    """Map an ERUDI_LOG_LEVEL value to a logging level, defaulting to INFO.

    Args:
        raw: Raw environment value ("DEBUG", "info", ...) or None.

    Returns:
        int: A stdlib logging level. Unknown/empty values fall back to INFO.
    """
    if not raw:
        return DEFAULT_LOG_LEVEL
    level = logging.getLevelName(raw.strip().upper())
    return level if isinstance(level, int) else DEFAULT_LOG_LEVEL


# ----------------------------
# Request-id injection
# ----------------------------
class RequestIdFilter(logging.Filter):
    """Inject the current request id into every record (``-`` outside requests).

    Attached to both the logger and its handlers so records logged through
    child loggers (which bypass ancestor logger filters) are still tagged.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


_REQUEST_ID_FILTER = RequestIdFilter()


class DataUrlFilter(logging.Filter):
    """Reduce every ``data:<mime>;base64,`` payload to its length, in the message
    and in the traceback (#760).

    A failed image decode quotes the whole data URL back in its exception, and
    `logger.exception` would write it. The message is rendered here and the
    traceback text cached on the record (`Formatter.format` reuses
    ``exc_text``), so every formatter and handler sees the reduced text.
    Attached to the handlers, so records bridged from other libraries are
    covered too.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        reduce_record(record)
        return True


_DATA_URL_FILTER = DataUrlFilter()


def attach_data_url_filter(*logger_names: str) -> None:
    """Put the data-URL filter on the handlers of other libraries' loggers.

    For loggers that do not propagate to ours (``uvicorn.error`` writes its
    "Exception in ASGI application" to stderr through its own handler).
    """
    for name in logger_names:
        for handler in logging.getLogger(name).handlers:
            if _DATA_URL_FILTER not in handler.filters:
                handler.addFilter(_DATA_URL_FILTER)


# What a request's path may cost a record: anything past it is cut.
LOGGED_PATH_MAX_CHARS = 512

# Every character a log reader may take for a line break: the C0 controls (CR,
# LF, and the separators str.splitlines() honours), DEL, the C1 controls (NEL
# among them) and the Unicode line and paragraph separators.
_LINE_BREAKING = re.compile("[\x00-\x1f\x7f-\x9f\u2028\u2029]")


_MEMORY_PATH = re.compile(r"^(/erudi/memory/)(?!folder$).+$", re.DOTALL)


def loggable_path(path: str, limit: int = LOGGED_PATH_MAX_CHARS) -> str:
    """A request path as a record may write it: on one line, and bounded.

    The path is the client's text, and any page in a browser can send a
    request to the loopback API: a ``%0A`` the server decodes would otherwise
    start a line of the page's own in backend.log (a forged ERROR, which the
    Diagnostics page and the end-to-end suite read). Each line-breaking
    character is written percent-encoded (UTF-8), as it came over the wire,
    and a path longer than ``limit`` is cut, its length said.

    A memory's id is left out (``_MEMORY_PATH``): the user may have named its
    file, and a memory's words reach no log (docs/logging.md).
    """
    path = _MEMORY_PATH.sub(r"\1<id>", path)
    text = _LINE_BREAKING.sub(lambda m: urllib.parse.quote(m.group(), safe=""), path)
    if len(text) > limit:
        text = f"{text[:limit]}...({len(path)} chars)"
    return text


# ----------------------------
# Formatters
# ----------------------------
def utc_formatter(fmt: str) -> logging.Formatter:
    """Build a formatter emitting UTC ISO-8601 timestamps with ms and Z suffix."""
    formatter = logging.Formatter(fmt, datefmt=LOG_DATEFMT)
    formatter.converter = time.gmtime
    return formatter


class CustomFormatter(logging.Formatter):
    """Custom formatter to add colors for console output and shorten pathname."""

    grey = "\x1b[38;21m"
    yellow = "\x1b[33;21m"
    red = "\x1b[31;21m"
    bold_red = "\x1b[31;1m"
    blue = "\x1b[34;21m"
    reset = "\x1b[0m"

    FORMATS = {
        logging.DEBUG: blue + "[DEBUG] " + _CONSOLE_BODY + reset,
        logging.INFO: grey + "[INFO]  " + _CONSOLE_BODY + reset,
        logging.WARNING: yellow + "[WARN]  " + _CONSOLE_BODY + reset,
        logging.ERROR: red + "[ERROR] " + _CONSOLE_BODY + reset,
        logging.CRITICAL: bold_red + "[CRIT] " + _CONSOLE_BODY + reset,
    }

    def __init__(self):
        super().__init__(datefmt=LOG_DATEFMT)
        # Pre-build one UTC formatter per level instead of one per record.
        self._formatters = {level: utc_formatter(fmt) for level, fmt in self.FORMATS.items()}

    def format(self, record):
        """Format log record with color codes and shortened paths.

        Args:
            record: LogRecord instance containing log event information.

        Returns:
            str: Formatted log message with ANSI color codes.

        Note:
            The shortened path (from "backend/") is computed into a dedicated
            ``short_path`` attribute — mutating ``record.pathname`` in place
            would leak the truncation to every other handler formatting the
            same record.
        """
        backend_idx = record.pathname.find("backend/")
        record.short_path = record.pathname[backend_idx:] if backend_idx != -1 else record.pathname
        formatter = self._formatters.get(record.levelno) or self._formatters[logging.INFO]
        return formatter.format(record)


# ----------------------------
# Another library's records
# ----------------------------
class RootFileBridge(logging.Handler):
    """Forward records logged by other libraries into ``backend.log``.

    Handlers hang off the ``erudi`` logger, so a record that does not carry
    that name used to reach no file at all: ``pgserver`` quoting the
    postmaster's log after a failed start, Alembic explaining a refused
    migration, uvicorn's ``Application startup failed``, huggingface_hub's
    warnings -- all of it went to the stdlib's ``lastResort`` handler on
    stderr. That reaches the app log at best, never ``backend.log``, and so
    never the Diagnostics page.

    This handler sits on the ROOT logger, which every library propagates to,
    and hands what reaches it to the file handler the app already owns.
    Forwarding rather than a second ``RotatingFileHandler`` on the same path:
    two rotating handlers over one file rotate over each other -- one renames
    the file the other is still writing into -- and a log that loses records
    while rotating is exactly what this is meant to prevent. It also means one
    formatter, so a third-party record is written in the same shape as ours
    and the Diagnostics reader parses it like any other.

    The console handler is deliberately NOT bridged: the backend's stdout is
    the newline-delimited JSON channel ``run.py`` and the Electron main
    process parse, and a library writing into it would break the launcher.

    Records already carrying the app's own name are dropped here: they reached
    the file through the ``erudi`` logger's own handlers before propagating to
    root, and a record must land exactly once.

    A record matching ``_INFO_DEMOTED_LOGGER_FUNCS`` (logger name AND function
    name) is written at ``INFO`` instead of its own level: it stays in
    ``backend.log`` but off the Diagnostics page's error list.

    The file handler's :class:`DataUrlFilter` runs on what is forwarded, so a
    library's record has its data URLs reduced like ours (in place: the
    message and traceback text of the shared record, nothing else).
    """

    def __init__(self, target: logging.Handler, app_logger_name: str = APP_LOGGER_NAME) -> None:
        super().__init__(level=ROOT_BRIDGE_LEVEL)
        self._target = target
        self._app_name = app_logger_name
        self._app_prefix = f"{app_logger_name}."

    def emit(self, record: logging.LogRecord) -> None:
        """Hand the record to the file handler, unless the app already wrote it."""
        if record.name == self._app_name or record.name.startswith(self._app_prefix):
            return
        if (record.name, record.funcName) in _INFO_DEMOTED_LOGGER_FUNCS:
            # Never change the level of the incoming record: other handlers on
            # root still see it as it was. (The target's data-URL filter does
            # rewrite the message and traceback text of the record it handles,
            # in place and on purpose: a data URL is reduced for every
            # handler.) `Handler.handle` applies filters but not the
            # target's own level (only `Logger.callHandlers` does), so that
            # check is repeated here for the demoted copy.
            demoted = logging.makeLogRecord(record.__dict__)
            demoted.levelno = logging.INFO
            demoted.levelname = "INFO"
            if demoted.levelno >= self._target.level:
                self._target.handle(demoted)
            return
        # `handle` (not `emit`) so the target's own level, filters -- the
        # request-id injection among them -- and formatter all apply.
        self._target.handle(record)


def _attach_root_file_bridge(file_handler: logging.Handler) -> RootFileBridge:
    """Put exactly one bridge on the root logger, pointing at the live file handler.

    Idempotent: a bridge left by an earlier ``configure_logger`` is removed
    first, so a reconfiguration never stacks bridges or leaves one pointing at
    a file handler that has since been closed.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, RootFileBridge):
            root.removeHandler(handler)
            handler.close()
    bridge = RootFileBridge(file_handler)
    root.addHandler(bridge)
    return bridge


# ----------------------------
# Logger setup
# ----------------------------
def configure_logger(name: str = APP_LOGGER_NAME) -> logging.Logger:
    """(Re)apply handlers, level, formatters and filters from the environment.

    Reads ERUDI_LOG_LEVEL (default INFO) and applies it to the logger and to
    both handlers. Idempotent: handlers previously attached to this logger
    are removed and closed first, so it is safe to call again (e.g. from
    tests after monkeypatching the environment).

    Args:
        name: Logger name to configure. Defaults to "erudi".

    Returns:
        logging.Logger: The configured logger instance.
    """
    runtime_paths = ensure_runtime_paths_initialized()
    log_dir = runtime_paths.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / LOG_FILE_NAME

    level = resolve_log_level(os.environ.get("ERUDI_LOG_LEVEL"))

    logger = logging.getLogger(name)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    logger.setLevel(level)
    if _REQUEST_ID_FILTER not in logger.filters:
        logger.addFilter(_REQUEST_ID_FILTER)

    # Console handler (for development)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(CustomFormatter())
    ch.addFilter(_REQUEST_ID_FILTER)
    ch.addFilter(_DATA_URL_FILTER)
    logger.addHandler(ch)

    # File handler (rotating)
    fh = RotatingFileHandler(
        filename=log_file,
        maxBytes=MAX_LOG_FILE_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(utc_formatter(FILE_LOG_FORMAT))
    fh.addFilter(_REQUEST_ID_FILTER)
    fh.addFilter(_DATA_URL_FILTER)
    logger.addHandler(fh)

    # Other libraries log to their own names, which reach the root logger and
    # nothing else. Bridge root to this file handler -- and only to it -- so
    # their warnings and failures land in backend.log too.
    if name == APP_LOGGER_NAME:
        _attach_root_file_bridge(fh)

    return logger


def get_logger(name: str = "erudi") -> logging.Logger:
    """Create or retrieve a configured logger instance.

    If a logger with the given name (or one of its ancestors) already has
    handlers, returns the existing instance to prevent duplicate handler
    registration — child loggers such as "erudi.domains.llms" propagate to
    the "erudi" handlers. Otherwise the logger is configured from scratch
    via configure_logger().

    Args:
        name: Logger name, typically "erudi" or "erudi.<module>".
            Defaults to "erudi".

    Returns:
        logging.Logger: Configured logger instance with console and file handlers.
    """
    logger = logging.getLogger(name)
    if logger.hasHandlers():
        return logger  # Avoid duplicate handlers
    return configure_logger(name)


# ----------------------------
# Silence noisy third-party loggers
# ----------------------------
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)
logging.getLogger("httpcore2").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
# The clients of the cloud providers log whole requests at DEBUG (#901).
for _name in ("openai", "anthropic"):
    logging.getLogger(_name).setLevel(logging.WARNING)
# uvicorn's per-request access log is replaced by the request-logging
# middleware (src.core.api.RequestLoggingMiddleware); run.py also passes
# access_log=False to uvicorn.Config.
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

# ----------------------------
# Global logger instance
# ----------------------------
logger = configure_logger()
