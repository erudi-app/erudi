"""Cross-platform launcher for the Erudi FastAPI backend.

This module boots the FastAPI application in a background thread while
emitting newline-delimited JSON events for the Electron frontend. The
launcher is designed to run identically in development (editable source
tree) and in PyInstaller bundles targeting macOS, Windows, and Linux across
CUDA, MLX, and CPU builds.

**Lifecycle events (newline-delimited JSON to stdout):**
    - {"event": "starting", "arch": "...", "mode": "dev|prod", "data_path": "...", "port": N, "first_run": bool}
    - {"event": "phase", "phase": "preparing_database|recovering_database|running_migrations|loading_catalog"}
    - {"event": "ready", "port": N}
    - {"event": "shutdown"}
    - {"event": "startup_error", "code": "ERROR_CODE", "message": "..."}

    Every event also carries {"ts": "<UTC ISO-8601 ms, Z>"} (stamped by
    src.launcher.events.emit_event) so it can be correlated with the backend
    and Electron logs.

**Supported error codes:**
    - DATA_DIR_IN_USE: Another backend holds the data folder's lock (checked
      before anything touches the embedded cluster; the frontend respawns for
      up to 30 s while the previous backend ends)
    - NO_PORT_AVAILABLE: Every candidate port in the scan range is busy
    - CRASH_BEFORE_READY: Backend thread exited before binding port
    - PORT_TIMEOUT: Server did not bind within the startup window
    - IMPORT_ERROR: Failed to import FastAPI application
    - DATA_PREP_ERROR: Failed to prepare data directories
    - UNEXPECTED_ERROR: Unhandled exception in server thread
    - POLLING_ERROR: Unhandled exception in startup polling loop

**Key responsibilities:**
    * Parse command-line arguments (--port) for flexible port binding.
    * Answer --build-flags (the CI checks of the frozen backend): print the
      compiled smoke-build flag, the seam lock and the seam modules as
      KEY=value lines, no JSON event, and exit 0 before anything else starts.
    * Normalize environment variables for deterministic third-party libs (TOKENIZERS_PARALLELISM, etc.).
    * Point SSL_CERT_FILE at the system CA bundle (Linux) or the bundled certifi file in a frozen build whose OpenSSL has no
      default CA file (#758).
    * Configure asyncio selector policy on Windows for library compatibility.
    * Redirect data/log directories to user-writable locations on bundled builds.
    * Preserve macOS symlink behavior while adopting OS-appropriate folders on Windows/Linux.
    * Initialize multiprocessing spawn settings before importing heavy modules.
    * Guard startup with readiness polling (127.0.0.1:PORT), crash detection, and a
      first-run-aware timeout (longer on first boot, which pays a one-time initdb).
    * Support all build variants (CPU, CUDA, MLX) transparently via ERUDI_BUILD_VARIANT env var.
    * Watch stdin for EOF when ERUDI_WATCH_STDIN=1 (Electron's Windows graceful-quit
      signal, since there is no SIGTERM to relay) and turn it into a clean uvicorn shutdown.
    * Watch the parent process for death (SIGKILLed Electron main leaves no one to
      kill us, #224) and turn a reparenting into the same clean shutdown. Opt out
      with ERUDI_NO_PARENT_WATCHDOG=1 for deliberately detached runs (nohup/setsid).
    * Hold an OS lock on the data folder for the life of the process, so two
      backends never share one cluster (DATA_DIR_IN_USE).
    * Give backend.log to the running app version (ERUDI_APP_VERSION, passed by
      Electron, #576): at the first start of another version the old file goes
      into the numbered history before the logger opens it.
    * Bound the exit (#706): every shutdown path (SIGTERM/SIGINT, stdin EOF,
      parent death) goes through request_shutdown, which interrupts the model
      downloads and the conversation turns at once (#817: each turn ends like
      a Stop, its answer persisted, before the lifespan stops anything); the
      launcher stops waiting for the server thread EXIT_GRACE_SECONDS after the lifespan reported its services stopped (or
      SHUTDOWN_HARD_LIMIT_SECONDS after the request), and an exit deadline ends
      the process if a thread (a transfer parked in a network read) still holds
      the interpreter's exit EXIT_GRACE_SECONDS later.

**Usage:**
    Development:
        PYTHONPATH=backend python backend/run.py --port 8000

    Packaged (PyInstaller):
        ./backend --port 8000

    From Electron (frontend/src/main.js):
        spawn('./backend/backend', ['--port', '8000'])
"""

from __future__ import annotations

import asyncio
import os
import platform
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    import uvicorn
    from src.launcher import RuntimePaths


import argparse
import traceback

from src.launcher.events import emit_event, emit_phase

STARTUP_TIMEOUT_SECONDS = 120
# First boot also pays a one-time embedded-Postgres initdb (plus a cold disk
# cache / AV first-scan of the freshly extracted bundle), so allow much longer
# before declaring failure. The frontend mirrors this budget.
FIRST_RUN_TIMEOUT_SECONDS = 300
READINESS_POLL_SECONDS = 0.25

# Erudi's canonical port. 27182 = the leading digits of Euler's number e
# (2.7182…) — a wink for an app built for erudites. Practically, it's a good
# choice on every OS: IANA-unassigned, it sits below every OS's ephemeral range
# (Linux 32768–60999, Windows/macOS 49152–65535, plus Windows Hyper-V/WSL
# exclusions live inside that range), and it's clear of the crowded dev/LLM
# defaults Erudi users are likely to run alongside it (Ollama 11434, LM Studio
# 1234, vLLM 8000, llama.cpp/Tomcat 8080). The renderer never assumes this value:
# it learns the *actual* bound port from the `starting`/`ready` events. This is
# only the try-first default; find_available_port() scans forward on collision.
CANONICAL_PORT = 27182
# The backend scans 27182–27199 and stops short of 27200, which is where the
# inference pools live (llama.cpp 27200–27299, MLX 27300–27399) — so the three
# local servers can never fight over a port. Erudi's whole footprint is 271xx–273xx.
PORT_SCAN_COUNT = 18

# Parent-death watchdog cadence (#224). Cheap (one getppid()/psutil check per
# tick), so a few seconds keeps orphan lifetime short without busy-polling.
PARENT_POLL_SECONDS = 2.0

# Bound on uvicorn's wait for in-flight requests once should_exit is set.
# uvicorn's default (None) waits FOREVER, which is exactly the observed orphan:
# a SIGKILLed Electron mid-generation left the backend generating to completion
# (#224). Bounded, every should_exit path (parent watchdog, SIGTERM relay,
# stdin EOF) cancels the leftover tasks and still runs the lifespan shutdown
# (inference child terminated, embedded Postgres stopped) promptly. The
# conversation turns do not wait for it: request_shutdown interrupts them, so
# their streams end within moments, persisted (#817); what is still open past
# it is cancelled, and the lifespan's first step waits for what those requests
# still write (src.core.api.CONVERSATION_WORK_STOP_SECONDS).
#
# Every bound of a shutdown is part of the budget shared with Electron, whose
# wait before the hard kill is longer than this process can take to exit
# (backend/tests/fixtures/shutdown_budget.json, checked on both sides).
GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 5

# Once the lifespan has stopped every service (embedded Postgres last), what
# the process still runs is not worth waiting for: a model transfer parked in
# a network read holds the server thread's loop and the interpreter's exit
# (which joins executor threads) for as long as the transfer lasts (#706).
# The wait for the server thread and the process exit are each bounded by it.
EXIT_GRACE_SECONDS = 2.0
# uvicorn starts the lifespan shutdown at most GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
# after should_exit (plus its loop tick and a 0.1 s pause). A lifespan that has
# not begun stopping its services by that and this margin never will: the
# server loop is stuck (a call blocking it), and waiting for the hard limit
# would only make a restart take a minute (#817). The launcher leaves then.
LIFESPAN_START_MARGIN_SECONDS = 3.0
LIFESPAN_START_LIMIT_SECONDS = GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS + LIFESPAN_START_MARGIN_SECONDS
# Outer bound from the shutdown request itself, for a lifespan shutdown that
# never reports: with the data-folder lock, an immortal backend would keep
# the next Erudi from starting. Every bounded step of a clean shutdown fits
# inside it, and Electron waits longer than it plus EXIT_GRACE_SECONDS before
# its hard kill (backend/tests/fixtures/shutdown_budget.json).
SHUTDOWN_HARD_LIMIT_SECONDS = 60.0

# Held for the whole life of the process (see src/launcher/data_dir_lock.py);
# the OS releases it when the process ends.
_DATA_DIR_LOCK = None


def log_startup_failure(code: str, message: str, exc: "BaseException | None" = None) -> None:
    """Write a startup failure to ``backend.log``, with the traceback when there is one.

    The JSON ``startup_error`` event on stdout tells Electron WHAT failed; this
    record tells a maintainer WHY, in the file the Diagnostics panel reads.
    The logger is imported lazily because it needs the runtime paths, and a
    failure before they exist (``DATA_PREP_ERROR``) falls back to stderr, which
    Electron copies into its own log with the same ``[ERROR]`` marker.
    """
    try:
        from src.core.logging import logger
    except Exception:
        print(f"[ERROR] startup_error {code}: {message}", file=sys.stderr, flush=True)
        if exc is not None:
            traceback.print_exception(exc, file=sys.stderr)
        return
    logger.error(f"startup_error {code}: {message}", exc_info=exc)


def parse_args():
    """Parse command-line arguments for launcher."""
    parser = argparse.ArgumentParser(description="Erudi backend launcher")
    parser.add_argument(
        "--port",
        type=int,
        default=CANONICAL_PORT,
        help=f"Port to bind FastAPI server (default: {CANONICAL_PORT})",
    )
    parser.add_argument(
        "--build-flags",
        action="store_true",
        help=(
            "Print the compiled smoke-build flag, the seam lock and the seam modules, "
            "then exit without starting anything"
        ),
    )
    parser.add_argument(
        "--bashkit-probe",
        action="store_true",
        help="Check that the shell tool's dependencies import and work, then exit",
    )
    return parser.parse_args()


def print_build_flags() -> None:
    """The ``--build-flags`` mode: one ``KEY=value`` line each, no event.

    Never spawned by Electron: release.yml and app-build-smoke.yml run it on
    the frozen backend to read what the spec compiled into it
    (src/core/build_flags.py). It runs before anything else of the launcher,
    so it touches no data folder, no port and no cluster.
    """
    from src.core.build_flags import build_flags_report

    print("\n".join(build_flags_report()), flush=True)


def configure_library_env() -> None:
    """Tame noisy third-party libraries, and close every known egress switch.

    Two different rules apply here, and the difference matters.

    Performance knobs use ``setdefault``: an operator who pins a thread count
    means it, and overriding them would be rude.

    Anything that can send data off the machine is **hard-set**, because these
    variables are not ours to negotiate. The backend inherits the user's whole
    environment (the Electron main process passes ``process.env`` through), and
    ``load_dotenv()`` walks up from the working directory, so a value can arrive
    from a shell profile or a stray ``.env`` several levels up without anyone
    intending it. ``setdefault`` would honour that value; a local-first app
    must not.

    ``LANGSMITH_TRACING`` / ``LANGCHAIN_TRACING_V2`` are the serious one.
    ``langsmith`` is a transitive dependency of langchain and ships inside the
    frozen build, and either variable is enough to make LangChain POST the full
    system prompt, the knowledge-base excerpts, the user's question and the
    model's answer to ``api.smith.langchain.com``. Nothing in the UI would say
    so. The legacy name is set alongside the current one because old shell
    profiles outlive library renames.
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")

    # Egress switches: assigned, never defaulted. See the docstring.
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"  # local-first egress hygiene (#109)
    # Hugging Face downloads use the regular file CDN, never the Xet storage
    # service (HfFileSystem.get_file falls back to plain fsspec streaming for
    # the app's own callback). The packaged app does not ship hf_xet, so this
    # keeps a dev run identical to it and keeps that service off the network
    # list (#533).
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    # One deliberate escape hatch, for a contributor debugging the agent layer.
    # It has to be typed out in full, which is the point: turning it on means
    # accepting that conversations leave the machine.
    if os.getenv("ERUDI_ALLOW_LANGSMITH_TRACING") != "1":
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"


# Where the Linux distributions keep their CA bundle, in the order tried
# (Debian/Ubuntu, Fedora/RHEL, Alpine/Arch, RHEL extracted store).
LINUX_SYSTEM_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/cert.pem",
    "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
)


def configure_tls_trust_store(
    *,
    environ=None,
    frozen: bool | None = None,
    platform_name: str | None = None,
    default_verify_paths=None,
    certifi_where=None,
    path_exists=None,
) -> str | None:
    """Give the frozen backend a TLS trust store when OpenSSL's default is empty (#758).

    In the packaged macOS app ``_ssl`` links ``libcrypto`` from psycopg_binary,
    compiled with an OPENSSLDIR (``/tmp/libpq.build``) that does not exist on
    the user's machine. ``ssl.create_default_context()`` then loads no CA, and
    every verified HTTPS connection built on it (ddgs' DuckDuckGo engine, whose
    httpx client passes no cafile) fails with ``CERTIFICATE_VERIFY_FAILED``.
    OpenSSL reads ``SSL_CERT_FILE`` whenever a context loads its default paths,
    so pointing it at a CA file fixes every such caller at once.

    Acts only when all of these hold, and returns the line to log (ASCII, no
    secret) when it acted, ``None`` otherwise:

    * the process is frozen (a dev venv has a working store);
    * the platform is not Windows (there ``load_default_certs`` reads the
      system certificate store whatever OpenSSL's default file is);
    * the user set no ``SSL_CERT_FILE`` (a corporate proxy's CA stays theirs);
    * the default cafile does not exist (a Linux distro with a real store is
      left alone);
    * a CA file is found: on Linux the first existing system bundle of
      ``LINUX_SYSTEM_CA_BUNDLES``, else (and always on macOS) certifi's file.

    ``SSL_CERT_DIR`` is not consulted: OpenSSL loads it in addition to the
    file, so a user's directory keeps working next to certifi's file. A ``SSL_CERT_FILE`` in a ``.env`` file is not seen (loaded later); only the
    process environment counts. Must run
    before anything creates an SSL context.
    """
    import ssl

    if environ is None:
        environ = os.environ
    if frozen is None:
        frozen = is_frozen()
    if platform_name is None:
        platform_name = sys.platform
    if default_verify_paths is None:
        default_verify_paths = ssl.get_default_verify_paths
    if path_exists is None:
        path_exists = os.path.exists

    if not frozen or platform_name == "win32":
        return None
    if environ.get("SSL_CERT_FILE"):
        return None

    paths = default_verify_paths()
    default_cafile = paths.cafile or paths.openssl_cafile
    if default_cafile and path_exists(default_cafile):
        return None

    chosen = None
    label = "the bundled certifi file"
    if platform_name.startswith("linux"):
        # The bundled libcrypto is the build runner's (Ubuntu, /usr/lib/ssl):
        # on Fedora or Arch its default path does not exist but a real system
        # store does, and it may carry the user's corporate CAs.
        for candidate in LINUX_SYSTEM_CA_BUNDLES:
            if path_exists(candidate):
                chosen = candidate
                label = "the system CA bundle"
                break
    if chosen is None:
        if certifi_where is None:
            import certifi

            certifi_where = certifi.where
        chosen = certifi_where()
        if not path_exists(chosen):
            return None

    environ["SSL_CERT_FILE"] = chosen
    return f"TLS trust store: the default CA file is missing, SSL_CERT_FILE set to {label} {chosen}"


def set_event_loop_policy() -> None:
    """Force selector event loop on Windows for broader library compatibility."""
    if platform.system() == "Windows":
        from asyncio import WindowsSelectorEventLoopPolicy

        asyncio.set_event_loop_policy(WindowsSelectorEventLoopPolicy())


def configure_stdio() -> None:
    """Force UTF-8 (never-raising) line-buffered stdout/stderr.

    The frozen interpreter ignores PYTHONUTF8 (PyInstaller pre-initializes
    CPython), so without this the streams inherit the locale code page
    (cp1252 on Windows) and any Unicode character in a log line blows up the
    console log handler, which writes to sys.stdout (#168). errors="replace"
    is the last-resort net: a log write can degrade a character to '?' but can
    never raise. Line buffering keeps JSON lifecycle events flushed promptly.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
            except Exception:
                pass  # exotic stream: keep whatever it supports


def is_frozen() -> bool:
    """Return True when running from a PyInstaller bundle."""
    return getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")


def backend_root_dir() -> Path:
    """Resolve the backend root directory for both dev and bundled modes."""
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        bundle_dir = Path(getattr(sys, "_MEIPASS", exe_dir))

        candidates = [
            exe_dir / "backend",
            bundle_dir / "backend",
            bundle_dir,
        ]
        for candidate in candidates:
            # PyInstaller 6.x onedir: Python src is compiled into PYZ (no src/ dir),
            # but data files like artifacts/ are present in _internal/ (bundle_dir).
            if (candidate / "src").exists() or (candidate / "artifacts").exists():
                return candidate
        # Last resort: prefer bundle_dir (_internal/) over exe_dir so that
        # artifact paths resolve correctly in PyInstaller 6.x onedir builds.
        return bundle_dir if bundle_dir != exe_dir else exe_dir

    return Path(__file__).resolve().parent


def ensure_backend_on_path(backend_dir: Path) -> None:
    """Insert the backend directory on sys.path if needed."""
    backend_str = str(backend_dir)
    if backend_str not in sys.path:
        sys.path.insert(0, backend_str)


def ensure_working_directory(backend_dir: Path) -> None:
    """Switch the process working directory to the backend root.

    Best-effort: every path the backend opens is absolute (runtime_paths), so
    a chdir that fails changes nothing that matters.
    """
    try:
        os.chdir(backend_dir)
    except Exception:
        pass


def force_mp_spawn() -> None:
    """Configure multiprocessing to use spawn start method safely."""
    try:
        import multiprocessing as mp

        mp.freeze_support()
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
    except Exception:
        # Expected only on exotic interpreters; on the ones we ship the MLX
        # child would then fail to spawn, and that failure is logged by the
        # engine with its own record.
        pass


def compute_first_run(data_dir: Path | str) -> bool:
    """True when the embedded Postgres cluster has not been initialized yet.

    The canonical first-run signal for the whole app is the absence of
    ``<data_dir>/postgres/PG_VERSION`` — pgserver writes it once initdb
    completes. Used to widen the startup budget and to let the frontend show a
    "first launch may take longer" hint.
    """
    return not (Path(data_dir) / "postgres" / "PG_VERSION").exists()


def startup_timeout_seconds(first_run: bool) -> int:
    """Boot budget: longer on first run (one-time initdb), tighter afterwards."""
    return FIRST_RUN_TIMEOUT_SECONDS if first_run else STARTUP_TIMEOUT_SECONDS


def port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    """Return True when a TCP connection to the host:port succeeds."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def find_available_port(start_port: int, host: str, count: int = PORT_SCAN_COUNT) -> int | None:
    """Find a free port in [start_port, start_port + count). Returns None if all busy."""
    for port in range(start_port, start_port + count):
        if not port_open(host, port):
            return port
    return None


def kill_port_process(port: int) -> bool:
    """Attempt to kill process on given port. Returns True if successful."""
    import subprocess

    try:
        result = subprocess.run(
            ["lsof", "-ti", f":{port}"], capture_output=True, text=True, timeout=2
        )
        pid = result.stdout.strip()
        if pid:
            subprocess.run(["kill", "-9", pid], timeout=2)
            time.sleep(0.5)
            return True
    except Exception as exc:
        # lsof/kill absent (Windows) or timed out: the caller reports
        # NO_PORT_AVAILABLE, which names the port.
        print(f"[WARNING] could not free port {port}: {exc}", file=sys.stderr, flush=True)
    return False


def request_shutdown(server: "uvicorn.Server") -> None:
    """Ask the backend to stop: the single entry of every shutdown path.

    The model downloads are interrupted first, at once (#706): a download is
    a request's background task, which uvicorn waits for (bounded by
    GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS) before the lifespan shutdown runs, so
    an uninterrupted transfer would hold the whole shutdown. The conversation
    turns next (#817): each one ends like a Stop -- its answer persisted, its
    stream ending on ``done`` -- instead of streaming on until the process is
    killed. Then a model load in progress is told to stop (#818): after the
    turns, so a turn still waiting for its load leaves on that interrupted
    path, and before the lifespan's conversation drain, which a title
    loading the model would otherwise hold. Then uvicorn's exit flag is set.
    Safe from a signal handler and from any thread.
    """
    try:
        from src.domains.llms.services import interrupt_active_downloads

        interrupt_active_downloads()
    except Exception:
        # Never gate the exit flag below: the lifespan interrupts the
        # downloads again before it stops the database.
        pass
    try:
        from src.domains.conversations.turns import interrupt_active_turns

        interrupt_active_turns()
    except Exception:
        # Never gate the exit flag below: the lifespan's first step
        # interrupts the turns again and waits for them.
        pass
    try:
        from src.engines.base_engine import request_load_stop

        request_load_stop()
    except Exception:
        # Never gate the exit flag below: the lifespan tells the load to
        # stop again before its drain, and waits for it before the engine.
        pass
    server.should_exit = True


def _log_shutdown_cut_short(message: str) -> None:
    """One ERROR for a shutdown the launcher stops waiting for: the lifespan
    may not have stopped the database, and the next start then pays a crash
    recovery."""
    try:
        from src.core.logging import logger

        logger.error(message)
    except Exception:
        pass  # logging must never keep the process alive


def wait_for_server(
    server: "uvicorn.Server",
    server_thread: threading.Thread,
    services_stopped: threading.Event,
    *,
    services_stopping: "threading.Event | None" = None,
    start_limit: float = LIFESPAN_START_LIMIT_SECONDS,
    grace: float = EXIT_GRACE_SECONDS,
    hard_limit: float = SHUTDOWN_HARD_LIMIT_SECONDS,
    poll: float = 0.25,
) -> None:
    """Wait for the server thread; bounded only once a shutdown is under way.

    Returns when the thread ended, ``grace`` seconds after the lifespan
    reported its services stopped, ``start_limit`` seconds after the
    shutdown was requested when the lifespan has not begun stopping its
    services by then (``services_stopping``: a server loop that stuck never
    gets there, #817), or ``hard_limit`` seconds after the request, whichever
    comes first. A running backend is never cut short: every bound starts
    with the shutdown.
    """
    requested_at = None
    stopped_at = None
    while server_thread.is_alive():
        server_thread.join(timeout=poll)
        now = time.monotonic()
        if requested_at is None and server.should_exit:
            requested_at = now
        if stopped_at is None and services_stopped.is_set():
            stopped_at = now
        if stopped_at is not None and now - stopped_at >= grace:
            return
        if (
            requested_at is not None
            and services_stopping is not None
            and not services_stopping.is_set()
            and now - requested_at >= start_limit
        ):
            _log_shutdown_cut_short(
                f"The server loop did not start its shutdown {start_limit:g}s after it was "
                f"requested (it is stuck); exiting without it (the next start may run a "
                f"database crash recovery)"
            )
            return
        if requested_at is not None and now - requested_at >= hard_limit:
            # The operation did not happen: a last resort, hence an ERROR.
            _log_shutdown_cut_short(
                f"Shutdown not finished {hard_limit:g}s after it was requested; exiting "
                f"without it (the next start may run a database crash recovery)"
            )
            return


def arm_exit_deadline(grace: float = EXIT_GRACE_SECONDS, hard_exit=os._exit) -> threading.Thread:
    """End the process ``grace`` seconds from now if it is still running.

    Armed when ``main`` is about to return. The interpreter's exit joins every
    non-daemon thread and every ``concurrent.futures`` worker; a model transfer
    parked in a network read is one of them and would keep the process alive
    until the transfer ends (#706). This daemon thread keeps running during
    that join: if the exit has not completed in time it records which threads
    still hold it, flushes the log and ends the process (exit code 0, the
    shutdown itself is complete). An exit that completes in time ends this
    thread with the process, unseen.
    """

    def _expire() -> None:
        time.sleep(grace)
        try:
            import logging

            from src.core.logging import logger

            this = threading.current_thread()
            held_by = sorted(
                t.name
                for t in threading.enumerate()
                if t.is_alive() and t is not this and t is not threading.main_thread()
            )
            logger.warning(
                f"Exit still held {grace:g}s after the shutdown by thread(s) "
                f"{', '.join(held_by) or '(none)'}; ending the process"
            )
            logging.shutdown()
        except Exception:
            pass  # the exit below must happen whatever logging does
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass  # a closed stream must not keep the process alive
        hard_exit(0)

    thread = threading.Thread(target=_expire, name="exit-deadline", daemon=True)
    thread.start()
    return thread


def finish_after_ready(
    server: "uvicorn.Server",
    server_thread: threading.Thread,
    services_stopped: threading.Event,
    services_stopping: threading.Event,
) -> None:
    """The launcher's life after ``ready``: wait for the shutdown, then leave.

    The exit deadline is armed BEFORE the ``shutdown`` event is written: when
    the parent was killed (#706) stdout is a broken pipe, and nothing written
    to it may stand between the shutdown and a bounded exit.
    """
    wait_for_server(server, server_thread, services_stopped, services_stopping=services_stopping)
    arm_exit_deadline()
    emit_event({"event": "shutdown"})


def run_server(server: "uvicorn.Server") -> None:
    """Run the uvicorn server in the current thread; surface unexpected failures.

    uvicorn skips installing its own signal handlers when running outside the
    main thread — main() relays SIGTERM/SIGINT (the Electron quit path) via
    `server.should_exit` so the FastAPI lifespan shutdown actually runs
    (checkpointer close, embedded PostgreSQL stop) before the process exits.
    """
    try:
        server.run()
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # pragma: no cover - defensive
        log_startup_failure("UNEXPECTED_ERROR", f"Server thread crashed: {exc}", exc)
        emit_event(
            {
                "event": "startup_error",
                "code": "UNEXPECTED_ERROR",
                "message": f"Server thread crashed: {exc}",
            }
        )
        sys.exit(1)


# How often the Windows stdin watcher checks the pipe for EOF. Shutdown
# latency starts with this, inside the budget shared with Electron
# (backend/tests/fixtures/shutdown_budget.json): a quarter second is far
# inside it while staying invisible on the CPU.
_STDIN_POLL_SECONDS = 0.25


def stdin_watch_enabled() -> bool:
    """True when Electron asked the launcher to watch stdin for shutdown (opt-in).

    Electron sets ERUDI_WATCH_STDIN=1 when it spawns the backend. Leaving it
    unset (dev runs, the subprocess launcher tests) keeps stdin untouched, so
    the watcher is a no-op there.
    """
    return os.environ.get("ERUDI_WATCH_STDIN") == "1"


def _win_wait_for_stdin_eof(fd: int) -> None:
    """Windows: wait for the stdin pipe to close WITHOUT parking in the CRT.

    A blocking ``os.read`` here deadlocks the process loader (#321). ``os.read``
    enters the UCRT's ``_read()``, which takes the per-fd lock and then parks in
    ``ReadFile`` for the entire life of the process; while this daemon thread is
    parked there, ANY off-main-thread native import that pulls the OpenBLAS
    chain (numpy's bundled OpenBLAS) blocks
    forever inside ``LoadLibraryExW``. Bisected to this single env var: with
    ERUDI_WATCH_STDIN unset the same frozen bundle imports fine from a worker
    thread; with it set, the import never returns (identical frames, zero CPU).

    So on Windows the wait is a poll on the OS handle instead: PeekNamedPipe
    reports the write end closing as ERROR_BROKEN_PIPE, which is our EOF, and
    the CRT is never entered. Any bytes the parent sends are drained through
    ReadFile on the same handle for the same reason. Electron never writes to
    the backend's stdin, so the drain is defensive only.
    """
    import ctypes
    from ctypes import wintypes

    ERROR_BROKEN_PIPE = 109
    ERROR_PIPE_NOT_CONNECTED = 233

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    msvcrt = __import__("msvcrt")
    handle = msvcrt.get_osfhandle(fd)

    avail = wintypes.DWORD()
    read = wintypes.DWORD()
    buf = ctypes.create_string_buffer(4096)

    while True:
        ok = kernel32.PeekNamedPipe(
            wintypes.HANDLE(handle), None, 0, None, ctypes.byref(avail), None
        )
        if not ok:
            err = ctypes.get_last_error()
            if err in (ERROR_BROKEN_PIPE, ERROR_PIPE_NOT_CONNECTED):
                return  # parent closed the pipe: this is EOF
            # Not a pipe (console, file, redirected handle): there is no EOF
            # to watch for, so retire rather than fall back to the blocking read
            # this function exists to avoid. `_watch` catches this and returns.
            #
            # Retiring is safe because it is not the only shutdown path: the
            # parent-death watchdog (#224) pins the parent through psutil on its
            # own daemon thread, with no CRT involvement, and covers exactly the
            # case this one drops. The two are complementary; do not "fix" this
            # raise by reinstating os.read.
            raise OSError(err, "PeekNamedPipe failed on stdin")
        if avail.value:
            kernel32.ReadFile(
                wintypes.HANDLE(handle),
                buf,
                min(avail.value, len(buf)),
                ctypes.byref(read),
                None,
            )
            continue  # data, not EOF - keep watching
        time.sleep(_STDIN_POLL_SECONDS)


def start_stdin_eof_watcher(server: "uvicorn.Server") -> threading.Thread:
    """Request a graceful shutdown when the controlling stdin pipe closes.

    Windows has no SIGTERM to relay, so Electron signals a clean quit by
    closing the backend's stdin. EOF on that pipe flips uvicorn's exit flag,
    exactly like the POSIX signal relay, so the FastAPI lifespan shutdown
    (checkpointer close, embedded PostgreSQL stop) runs before the process
    exits.

    Two constraints shape how the wait is implemented, and they differ per
    platform:

    * It must never touch ``sys.stdin.buffer``. A blocking read on the shared
      BufferedReader holds that object's lock for as long as this daemon thread
      is parked; if the interpreter finalizes while it is still parked there
      (any exit path that is not the graceful stdin-EOF one -- e.g. a
      PORT_TIMEOUT sys.exit), CPython's buffered-IO finalization tries to
      acquire the same lock and aborts the process (_enter_buffered_busy ->
      exit 0xC0000005). Both platforms therefore work off the RAW fd (#283).
    * On Windows it must not park inside the CRT either. See
      ``_win_wait_for_stdin_eof`` -- a blocking ``os.read`` there deadlocks
      every off-main-thread native import in the frozen build (#321/#313).

    POSIX keeps the plain blocking ``os.read``: there is no loader lock to
    contend with and the CRT is not in the picture.

    Runs on a daemon thread and swallows any stdin error: a broken or absent
    stdin must never crash the launcher.
    """

    def _watch() -> None:
        stdin = sys.stdin
        if stdin is None:
            return  # no controlling stdin: nothing to watch
        try:
            fd = stdin.fileno()
        except Exception:
            return  # stdin closed/detached or has no real fd: leave it to signals
        try:
            if platform.system() == "Windows":
                _win_wait_for_stdin_eof(fd)
            else:
                while os.read(fd, 4096):  # blocks; b"" at EOF ends the loop
                    pass
        except Exception:
            return  # broken/absent stdin: nothing to watch, leave shutdown to signals
        try:
            from src.core.logging import logger

            logger.info("Parent closed stdin; requesting graceful shutdown")
        except Exception:
            pass  # logging must never gate the shutdown request below
        request_shutdown(server)

    thread = threading.Thread(target=_watch, name="stdin-eof-watcher", daemon=True)
    thread.start()
    return thread


def parent_watchdog_enabled() -> bool:
    """True unless ERUDI_NO_PARENT_WATCHDOG=1 opted the watchdog out.

    On by default everywhere, dev runs included: the predicate is a parent
    CHANGE (reparenting), and a dev's shell staying alive is the normal case,
    so plain ``python run.py`` from a terminal is unaffected. The opt-out is
    for deliberately detached runs (nohup/setsid, daemonized QA harnesses)
    where reparenting is expected and survival is intended (#224).
    """
    return os.environ.get("ERUDI_NO_PARENT_WATCHDOG") != "1"


def _parent_alive_probe(initial_ppid: int):
    """Build a zero-argument callable reporting whether the original parent lives.

    POSIX: the kernel rewrites ppid on parent death (reparenting to pid 1 or
    the nearest subreaper), so ``os.getppid() == initial_ppid`` is exact and
    dependency-free.

    Windows: ppid is never rewritten (a dead parent's pid may even be reused),
    so the parent is pinned through psutil (already a base dependency), whose
    ``is_running`` guards identity with the process create time. If the parent
    is already gone when the probe is built, it reports dead immediately; if
    psutil is unavailable for any reason, the probe reports alive forever and
    shutdown stays with the stdin-EOF watcher (#216) / taskkill.
    """
    if os.name == "posix":
        return lambda: os.getppid() == initial_ppid

    try:
        import psutil
    except Exception:
        return lambda: True  # no probe available: never force a shutdown

    try:
        parent = psutil.Process(initial_ppid)
    except psutil.NoSuchProcess:
        return lambda: False  # parent died before the watchdog started
    except Exception:
        return lambda: True
    return parent.is_running


def start_parent_watchdog(
    server: "uvicorn.Server",
    initial_ppid: int | None = None,
    poll_seconds: float = PARENT_POLL_SECONDS,
    parent_alive=None,
) -> threading.Thread:
    """Shut down cleanly when the parent process dies (#224).

    A SIGKILLed Electron main (crash, force-quit, power event) leaves no one
    to kill the backend: it survives orphaned with the embedded Postgres,
    holding the port, until an accidental stdout write to the dead parent's
    pipe SIGPIPEs it -- or forever. This watchdog detects parent death
    DIRECTLY: it records the parent at startup and polls; on a change
    (reparenting) it flips uvicorn's exit flag -- the exact same clean
    shutdown path as the SIGTERM relay and the stdin-EOF watcher -- so the
    FastAPI lifespan shutdown runs (inference child terminated, embedded
    Postgres stopped) and the port is released.

    The check runs BEFORE the first sleep so a parent that died during the
    long boot imports still triggers immediately. ``parent_alive`` is
    injectable for tests; production builds it from ``initial_ppid``.
    Runs on a daemon thread; a broken probe exits the thread without ever
    forcing a shutdown (signals/stdin-EOF remain in charge).
    """
    if initial_ppid is None:
        initial_ppid = os.getppid()
    if parent_alive is None:
        parent_alive = _parent_alive_probe(initial_ppid)

    def _watch() -> None:
        while True:
            try:
                alive = parent_alive()
            except Exception:
                return  # probe broke: never crash the launcher or force an exit
            if not alive:
                try:
                    from src.core.logging import logger

                    logger.info("Parent process died; requesting graceful shutdown")
                except Exception:
                    pass  # logging must never gate the shutdown request below
                request_shutdown(server)
                return
            time.sleep(poll_seconds)

    thread = threading.Thread(target=_watch, name="parent-death-watchdog", daemon=True)
    thread.start()
    return thread


def start_versioned_log(log_dir: Path) -> None:
    """Give ``backend.log`` to the running app version, then say so in it.

    The switch (``src.launcher.log_version``) renames the file, so it runs
    before ``src.core.logging`` is imported; the records go through the
    logger right after. Never stops the start: a log that keeps an older
    version's records is a lesser harm than a backend that does not start.
    """
    try:
        from src.launcher import log_version

        version = log_version.app_version_from_env()
        switch = log_version.switch_log_for_version(log_dir, version)

        from src.core.logging import logger

        log_version.record_log_version(logger, version, switch)
    except Exception as exc:
        # The logger may be what failed, so stderr (Electron echoes it into
        # the app log); stdout is the launcher's JSON event channel.
        print(f"Could not give backend.log to the running app version: {exc!r}", file=sys.stderr)


def main() -> None:
    """Launch the backend, supervising readiness and emitting lifecycle events."""
    # Recorded FIRST: the reference parent for the death watchdog. Captured
    # before the heavy imports below so a parent lost during boot is still a
    # detectable ppid CHANGE rather than the recorded baseline (#224).
    initial_ppid = os.getppid()

    args = parse_args()
    if args.build_flags:
        print_build_flags()
        return
    if args.bashkit_probe:
        # Like --build-flags, a CI mode: no event, nothing starts (src/core/bashkit_probe.py).
        from src.core.bashkit_probe import run_bashkit_probe
        import src.mcp_client.probe  # noqa: F401 -- registers the MCP client's check
        import src.shell.probe  # noqa: F401 -- registers the copy-on-write check

        sys.exit(run_bashkit_probe())
    requested_port = args.port
    host = "127.0.0.1"

    configure_library_env()
    tls_trust_note = configure_tls_trust_store()
    set_event_loop_policy()
    configure_stdio()

    backend_dir = backend_root_dir()
    ensure_backend_on_path(backend_dir)
    ensure_working_directory(backend_dir)

    mode = "prod" if is_frozen() else "dev"
    try:
        from src.launcher import get_runtime_paths, initialize_runtime_paths

        runtime_paths: "RuntimePaths"
        try:
            runtime_paths = initialize_runtime_paths(
                mode=mode,
                backend_root=backend_dir,
                packaged_data_dir=backend_dir / "data",
            )
        except ValueError:
            runtime_paths = get_runtime_paths()
    except Exception as exc:
        log_startup_failure("DATA_PREP_ERROR", f"Failed to prepare data directories: {exc}", exc)
        emit_event(
            {
                "event": "startup_error",
                "code": "DATA_PREP_ERROR",
                "message": f"Failed to prepare data directories: {exc}",
            }
        )
        sys.exit(1)
    else:
        data_dir = runtime_paths.data_dir

    # One backend per data folder, checked before anything touches it (the
    # embedded cluster above all): a backend still exiting, or a second app,
    # holds it. Held until the process ends; the OS releases it however the
    # process ends. Expected right after a quit (the previous backend is still
    # ending) and waited out by the frontend, which respawns for up to 30 s
    # and records the failure itself if the folder stays taken: INFO here.
    global _DATA_DIR_LOCK
    from src.launcher.data_dir_lock import DataDirInUse, acquire_data_dir_lock

    try:
        _DATA_DIR_LOCK = acquire_data_dir_lock(data_dir)
    except DataDirInUse as exc:
        try:
            from src.core.logging import logger

            logger.info(f"startup_error DATA_DIR_IN_USE: {exc}")
        except Exception:
            print(f"startup_error DATA_DIR_IN_USE: {exc}", file=sys.stderr, flush=True)
        emit_event({"event": "startup_error", "code": "DATA_DIR_IN_USE", "message": str(exc)})
        sys.exit(1)

    # backend.log belongs to the running app version (#576): at the first
    # start of another version the old file goes into the numbered history.
    # BEFORE the first import of src.core.logging, whose file handler opens
    # the file; AFTER the data-folder lock, so the previous backend (the one
    # an update replaced) has stopped writing to it.
    start_versioned_log(runtime_paths.log_dir)

    if tls_trust_note:
        from src.core.logging import logger

        logger.info(tls_trust_note)

    # Windows-only: bind Postgres/llama-server's lifetime to this process at
    # the kernel level, before either is ever spawned. Unlike the parent-death
    # watchdog below, this does not depend on this process staying alive to
    # react -- see windows_job.py for why that gap matters (#341).
    #
    # MUST run after initialize_runtime_paths() above, not before: importing
    # this module pulls in src.core.logging, whose module-level logger setup
    # calls ensure_runtime_paths_initialized() as a side effect. Doing that
    # BEFORE the real initialize_runtime_paths(mode="prod", ...) call above
    # got a chance to run silently locked in the wrong dev-mode data
    # directory (backend_root/"data", i.e. inside the frozen bundle itself)
    # for the rest of the process -- the later legitimate prod-mode call then
    # raises ValueError ("already initialized") and falls back to that wrong
    # path via get_runtime_paths(), so every model download and all app data
    # landed inside the installed app's own folder instead of the user data
    # dir, silently, with "mode": "prod" still printed in the ready event.
    # Reproduced on a real packaged build during QA; do not move this above
    # the runtime-paths block again.
    if platform.system() == "Windows":
        from src.launcher.windows_job import bind_children_to_this_process

        bind_children_to_this_process()

    force_mp_spawn()

    try:
        from src.main import app as fastapi_app
    except Exception as exc:  # pragma: no cover - defensive
        log_startup_failure("IMPORT_ERROR", f"Failed to import FastAPI application: {exc}", exc)
        emit_event(
            {
                "event": "startup_error",
                "code": "IMPORT_ERROR",
                "message": f"Failed to import FastAPI application: {exc}",
            }
        )
        sys.exit(1)

    # Find available port
    port = find_available_port(requested_port, host)

    if port is None:
        # Every candidate is busy — last resort, try to reclaim the middle of the
        # scan window. (POSIX-only via lsof/kill; a no-op on Windows, where this
        # branch is effectively unreachable since 18 consecutive busy ports is
        # absurd. NO_PORT_AVAILABLE is a transient code the frontend auto-retries.)
        fallback_port = requested_port + PORT_SCAN_COUNT // 2
        if kill_port_process(fallback_port):
            time.sleep(1)
            if not port_open(host, fallback_port):
                port = fallback_port

        if port is None:
            message = (
                f"Ports {requested_port}-{requested_port + PORT_SCAN_COUNT - 1} "
                f"all busy, failed to free {fallback_port}"
            )
            log_startup_failure("NO_PORT_AVAILABLE", message)
            emit_event({"event": "startup_error", "code": "NO_PORT_AVAILABLE", "message": message})
            sys.exit(1)

    first_run = compute_first_run(data_dir)
    emit_event(
        {
            "event": "starting",
            "arch": platform.machine(),
            "mode": mode,
            "data_path": str(data_dir),
            "port": port,
            "first_run": first_run,
        }
    )

    import uvicorn

    # Let the FastAPI lifespan emit startup-progress phases on the same stdout
    # stream (same process). Absent (e.g. plain uvicorn in dev), the lifespan
    # simply skips phase emission.
    fastapi_app.state.emit_phase = emit_phase
    # Set by the lifespan once every service is stopped: the exit is bounded
    # from there (wait_for_server, arm_exit_deadline).
    services_stopped = threading.Event()
    fastapi_app.state.services_stopped = services_stopped
    # Set by the lifespan when it begins stopping its services: a loop that
    # has not by LIFESPAN_START_LIMIT_SECONDS is stuck (wait_for_server).
    services_stopping = threading.Event()
    fastapi_app.state.services_stopping = services_stopping

    server = uvicorn.Server(
        # access_log=False: uvicorn's unstructured per-request lines are
        # replaced by the request-logging middleware (method, path, status,
        # duration, request id — see src.core.api.RequestLoggingMiddleware).
        # timeout_graceful_shutdown: bound the wait on in-flight requests once
        # should_exit is set (uvicorn's None default waits forever behind a
        # long generation), so every exit path still reaches the lifespan
        # shutdown promptly (#224).
        uvicorn.Config(
            fastapi_app,
            host=host,
            port=port,
            log_level="info",
            workers=1,
            access_log=False,
            timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
        )
    )
    # uvicorn.Config configured its loggers on construction. `uvicorn.error` does
    # not propagate to ours: its "Exception in ASGI application" goes to stderr
    # (copied into the app log by Electron), and quotes an undecodable image's
    # data URL in full unless its handlers carry the filter (#760).
    from src.core.logging import attach_data_url_filter

    attach_data_url_filter("uvicorn", "uvicorn.error", "uvicorn.access")

    def _request_graceful_shutdown(signum: int, frame: object) -> None:
        # Relay to uvicorn's exit flag (downloads interrupted first): the
        # server thread notices it, drains requests, runs the lifespan
        # shutdown (checkpointer → embedded PostgreSQL), then run_server
        # returns and the wait below unblocks.
        request_shutdown(server)

    signal.signal(signal.SIGTERM, _request_graceful_shutdown)
    signal.signal(signal.SIGINT, _request_graceful_shutdown)

    # Windows has no SIGTERM: Electron signals a graceful quit by closing our
    # stdin instead (opt-in via ERUDI_WATCH_STDIN). Watch for that EOF so the
    # lifespan shutdown still runs and the embedded Postgres stops cleanly (#216).
    if stdin_watch_enabled():
        start_stdin_eof_watcher(server)

    # Parent-death watchdog (#224): a SIGKILLed Electron main never runs its
    # cleanup, so the backend must notice the reparenting itself and take the
    # same clean shutdown path as SIGTERM/stdin-EOF. On by default (the
    # predicate is a ppid CHANGE, so a dev's living shell never trips it);
    # ERUDI_NO_PARENT_WATCHDOG=1 opts deliberately detached runs out.
    if parent_watchdog_enabled():
        start_parent_watchdog(server, initial_ppid=initial_ppid)

    server_thread = threading.Thread(target=run_server, args=(server,), daemon=True)
    server_thread.start()

    deadline = time.time() + startup_timeout_seconds(first_run)
    try:
        while time.time() < deadline:
            if port_open(host, port):
                emit_event({"event": "ready", "port": port})
                finish_after_ready(server, server_thread, services_stopped, services_stopping)
                break

            if not server_thread.is_alive():
                # Not logged here: the cause already is, with its traceback,
                # by the lifespan ("Startup failed") or by run_server
                # (UNEXPECTED_ERROR). This event only tells Electron.
                emit_event(
                    {
                        "event": "startup_error",
                        "code": "CRASH_BEFORE_READY",
                        "message": "Backend thread exited before binding the port",
                    }
                )
                sys.exit(1)

            time.sleep(READINESS_POLL_SECONDS)
        else:
            log_startup_failure(
                "PORT_TIMEOUT",
                f"Server did not bind port {port} within "
                f"{startup_timeout_seconds(first_run)}s (first_run={first_run})",
            )
            emit_event(
                {
                    "event": "startup_error",
                    "code": "PORT_TIMEOUT",
                    "message": "Server did not bind in time",
                }
            )
            sys.exit(1)
    except KeyboardInterrupt:
        emit_event({"event": "shutdown"})
        sys.exit(0)
    except Exception as exc:  # pragma: no cover - defensive
        log_startup_failure("POLLING_ERROR", f"Startup polling loop crashed: {exc}", exc)
        emit_event(
            {
                "event": "startup_error",
                "code": "POLLING_ERROR",
                "message": f"Startup polling loop crashed: {exc}",
            }
        )
        sys.exit(1)


if __name__ == "__main__":
    # MUST run before anything else (especially argparse): in PyInstaller
    # bundles the frozen exe is re-invoked as multiprocessing children and the
    # resource tracker. freeze_support() intercepts those relaunches and exits,
    # so our --port argparse never sees their internal args
    # ("-B -S -I -c from multiprocessing...") and the MLX inference subprocess
    # (multiprocessing.Process) can actually spawn.
    import multiprocessing

    multiprocessing.freeze_support()

    # NOTE: no logging.basicConfig here. A root handler would duplicate every
    # "erudi" log line on stdout (the app logger already owns a console
    # handler and propagates to root), polluting the JSON event stream the
    # Electron main process parses. Third-party WARNING+ records without
    # handlers still surface via logging.lastResort (stderr).
    main()
