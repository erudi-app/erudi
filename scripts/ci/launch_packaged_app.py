#!/usr/bin/env python3
"""Launch the PACKAGED Electron app on a runner, prove it comes up, close it.

The full-app smoke (app-build-smoke.yml) boots the bundled backend executable on
its own; this script launches the whole packaged app (Electron main process, which
spawns that backend) and checks, in order:

  1. the app starts with `--remote-debugging-port=0`; Chromium writes the port it
     got to `<root>/electron/DevToolsActivePort` (the user data folder main.js
     moves under ERUDI_DATA_ROOT), and `GET /json/version` answers on plain HTTP
     with an Electron user agent; then the window renders: over the app
     page's DevTools WebSocket (its `file://` page, never a `devtools://`
     one), `Runtime.evaluate` finds an element in its `#root` (React
     mounted: the loading screen renders without a backend), and not the
     app's error page (`data-testid="app-error-boundary"`, shown when the
     first render throws). The render is read within what is left of
     --cdp-timeout after `/json/version` answered, each read bounded by that
     and by CDP_REQUEST_SECONDS. A window that stays empty fails the launch
     with what it showed (its URL, its document's state, whether `#root`
     exists, or the exception the page answered with), a window on the error
     page fails it at once, and the app's log tails printed after it carry
     the window's console errors (`[renderer:console]`, main.js);
  2. the backend the app spawned: its port is read from the app log line
     `Backend reported ready on port N` (`<root>/logs/erudi-backend.log`), and
     `/erudi/health/` answers there with `status` and `db` both `ok`. The
     backend refuses every request without the launch's session token
     (`X-Erudi-Session`, #89), which the packaged app mints and takes from
     nowhere: it is read in the window, from the preload bridge the window's
     own code uses (`window.backendAPI.getSessionToken()` over DevTools), and
     is never logged nor written to the result or the summary;
  3. the app closes the way the OS closes it (page close on Windows and Linux,
     SIGTERM, a non-forced `taskkill` of the app's pid alone on Windows: its
     main process owns the windows and ends its own children), so main's
     `before-quit` stops the backend and its PostgreSQL: the app log says
     `Stopping backend process before quit`, the health route no longer
     answers at all (a refusal of the token-less probe is an answer: the
     backend still runs) and no `postmaster.pid` is left under the data root. Every stage
     waits longer than Electron itself waits for the backend
     (shutdown_budget.json), so an escalation never cuts the backend's own
     shutdown short. An app that ignores every stage is killed with its tree:
     its process group on POSIX; on Windows its descendants as one process
     listing shows them, each started no earlier than its parent, leaves
     first, each through a handle whose creation time must be the listed
     start, then the app through the handle this script holds (never
     `taskkill /T`: Windows keeps a dead parent's pid in its children's
     records, so an older process can name the app's pid; and never a pid by
     its number: a pid one kill frees may name a new process by the next).

Given a command after `--` (the end-to-end suite, frontend/e2e), the script runs
it between steps 2 and 3, while the app is up, and hands it the app through the
environment: `ERUDI_E2E_CDP_PORT`, `ERUDI_E2E_BACKEND_PORT`,
`ERUDI_E2E_DATA_ROOT`. The command does not run when the app did not come up
(DevTools, the window's render or the backend's health missing);
it is stopped after --command-timeout seconds; the app is closed and checked
after it whatever its outcome.

`--e2e` starts the app (and the command) in the end-to-end environment: the
inference-mock seams armed with the checkout's doubles (the chat mock,
tools/inference-mock/mock_server.py, and the embedding double), the mock's
control directory under the data root, the Hugging Face endpoint pointed at
the Hugging Face mock (tools/inference-mock/hf_mock_server.py, started here
before the app on a free loopback port, its fixtures under
`<data root>/hf-mock`, stopped once the app's close is checked), and the
updater off (`ERUDI_DISABLE_AUTOUPDATE=1`, honoured by a packaged smoke build
only). When the Hugging Face mock does not come up, the app is not launched. These
values replace the caller's, and the log names each variable it replaced
(never the replaced value). `--e2e` refuses a data root that is not empty: the
specs assume a first launch. `--e2e --relaunch` is the opposite: the data root
must hold an earlier launch (its data, its logs, the mock's control
directory), which the app starts on again, as after a quit. A relaunch reads
only what its own launch writes: the DevTools port file and the Hugging Face
mock's port file are removed before the start, and the app log's ready and
stop lines count from where the log ended when the app started. The seams arm
only in a smoke build (BUILD.md, "Smoke builds and release builds").

The job summary is written as the run goes: the launch facts before the
command, the command's own lines while it runs (it gets the summary file in
`ERUDI_E2E_SUMMARY_FILE`), the close facts last.

Interrupted (SIGINT, SIGTERM, SIGHUP, from the command line), it stops the
command, closes the app the normal way and stops the Hugging Face mock before
it ends (exit 130); a signal during the close is acted on once the close is done.

The app runs against a throwaway data root (ERUDI_DATA_ROOT: data, logs and
Electron's folders all live under it), never the runner's real home. All
durations count from the moment the app is started.

Stdlib only. Everything is printed with timestamps so a CI log alone shows where
a run stopped; a short Markdown summary goes to --summary-file (the workflow
passes $GITHUB_STEP_SUMMARY) and a JSON result to --result-file.

Usage:
    python scripts/ci/launch_packaged_app.py <app-executable> --data-root <dir>
        [--xvfb] [--e2e [--relaunch]] [--summary-file F] [--result-file F] [--summary-title T]
        [--command-cwd DIR] [--command-timeout S] [-- <command> ...]

Exit codes: 0 = launched, answered, closed cleanly (and the command, when
given, exited 0); 1 = any of those failed.
"""

import argparse
import base64
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HEALTH_PATH = "/erudi/health/"
READY_MARKER = "Backend reported ready on port "
STOP_MARKER = "Stopping backend process before quit"
SHUTDOWN_BUDGET = (
    pathlib.Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "shutdown_budget.json"
)
GRACE_MARGIN_SECONDS = 10
PLATFORM = sys.platform

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
# The seam variables the backend reads (backend/src/core/build_flags.py; the
# tests hold these names to it) and the doubles they start, in the checkout.
MOCK_INFERENCE_ARGV = "ERUDI_MOCK_INFERENCE_ARGV"
MOCK_EMBEDDER_ARGV = "ERUDI_MOCK_EMBEDDER_ARGV"
MOCK_MLX_SERVER = "ERUDI_MOCK_MLX_SERVER"
MOCK_MLX_EMBEDDER = "ERUDI_MOCK_MLX_EMBEDDER"
MOCK_CATALOG_URL = "ERUDI_MOCK_CATALOG_URL"
MOCK_KEYRING = "ERUDI_MOCK_KEYRING"
# The engine the end-to-end run drives, for the suite (the fixtures it
# installs follow it): `mlx` on macOS, `llama` (the llama.cpp engines) elsewhere.
E2E_ENGINE = "ERUDI_E2E_ENGINE"
# The command, word by word (a JSON array), that starts the MCP server double: the
# suite types it into the app's form, or runs it itself as an online server.
E2E_MCP_SERVER = "ERUDI_E2E_MCP_SERVER"
MCP_SERVER = pathlib.Path("tools/inference-mock/mcp_server.py")
# Chromium's switch that keeps the app away from the login keychain (macOS).
MOCK_KEYCHAIN_SWITCH = "--use-mock-keychain"
MOCK_SERVER = pathlib.Path("tools/inference-mock/mock_server.py")
EMBEDDING_DOUBLE = pathlib.Path("backend/tests/fixtures/fake_llama_embedding_server.py")
# The Hub every Hugging Face request of the app goes to (HF_ENDPOINT): the
# fixture repositories the specs download, served from the checkout.
HF_MOCK = pathlib.Path("tools/inference-mock/hf_mock_server.py")
# How long the Hugging Face mock may take to build its fixtures and listen,
# and to stop once asked.
HF_MOCK_START_SECONDS = 60
HF_MOCK_STOP_SECONDS = 10
# The launch's own bounds (each one a ceiling, the run returns as soon as the
# app answers), the suite's, and the close's (every graceful stage waits
# Electron's grace, then the kill): run_e2e_suite.py adds them up against the
# workflow step's timeout.
DEFAULT_CDP_TIMEOUT_SECONDS = 120
DEFAULT_HEALTH_TIMEOUT_SECONDS = 300
DEFAULT_HEALTH_POLL_TIMEOUT_SECONDS = 60
DEFAULT_COMMAND_TIMEOUT_SECONDS = 480
XVFB_START_SECONDS = 20
KILL_WAIT_SECONDS = 30
BACKEND_GONE_WAIT_SECONDS = 15
# One request of the close: a DevTools call (the page list, a page's close)
# and a probe of the backend's health. Also each read of the window's render.
CDP_REQUEST_SECONDS = 5
# How often the window's `#root` is read until it holds an element.
RENDER_POLL_SECONDS = 0.5
# The largest DevTools message read: an answer to the render read is a few
# hundred bytes; anything past this is not one.
CDP_MESSAGE_MAX_BYTES = 1 << 20
# RFC 6455's key suffix, hashed into the server's Sec-WebSocket-Accept.
WEBSOCKET_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
# What the window shows: read in the page, returned by value.
# The recovery page AppErrorBoundary shows when the app's render throws
# (APP_ERROR_BOUNDARY_TEST_ID, frontend/src/components/AppErrorBoundary.jsx):
# it fills #root as the app does.
ERROR_PAGE_SELECTOR = '[data-testid="app-error-boundary"]'
WINDOW_STATE_EXPRESSION = (
    "(() => { const root = document.getElementById('root');"
    " return { url: location.href, readyState: document.readyState,"
    " root: root !== null, children: root ? root.childElementCount : 0,"
    f" crashed: document.querySelector('{ERROR_PAGE_SELECTOR}') !== null }}; }})()"
)
# The launch's session token, read in the window (frontend/src/preload.js).
SESSION_TOKEN_EXPRESSION = "window.backendAPI.getSessionToken()"
SESSION_HEADER = "X-Erudi-Session"
BACKEND_PROBE_SECONDS = 2.0
XVFB_STOP_SECONDS = 10
_T0 = time.monotonic()


def log(message: str) -> None:
    try:
        print(f"[launch +{time.monotonic() - _T0:6.1f}s] {message}", flush=True)
    except (OSError, ValueError):
        pass  # no reader left (a closed terminal): the close must still run


# An interrupt asked for while a close is in progress waits for its end.
_closing = 0
_pending = False


def interrupt_on_signals() -> None:
    """Turn the first SIGINT, SIGTERM or SIGHUP into KeyboardInterrupt, so the
    `finally` blocks close the app; later ones are ignored. For the command
    lines only (this script's and run_e2e_suite.py's)."""
    signals = [
        s
        for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None))
        if s is not None and signal.getsignal(s) != signal.SIG_IGN
    ]

    def stop(signum, frame):
        global _pending
        for each in signals:
            signal.signal(each, signal.SIG_IGN)
        if _closing:
            _pending = True
        else:
            raise KeyboardInterrupt

    for each in signals:
        signal.signal(each, stop)


@contextlib.contextmanager
def uninterrupted():
    """A close that an interrupt must not cut: raised once it is done."""
    global _closing, _pending
    _closing += 1
    try:
        yield
    finally:
        _closing -= 1
        if not _closing and _pending:
            _pending = False
            raise KeyboardInterrupt


def electron_grace_seconds() -> float:
    """How long Electron waits for the backend before its own hard kill."""
    data = json.loads(SHUTDOWN_BUDGET.read_text(encoding="utf-8"))
    return data["electron"]["backend_shutdown_grace_ms"] / 1000


def default_grace() -> float:
    """Seconds to wait after each quit request: Electron's own wait plus a margin."""
    return electron_grace_seconds() + GRACE_MARGIN_SECONDS


@dataclasses.dataclass
class PollResult:
    ok: bool
    elapsed: float
    status: int | None = None
    body: str = ""
    detail: str = ""
    port: int | None = None


def poll_http(
    url, timeout, interval=0.5, alive=None, request_timeout=3.0, accept=None, headers=None
) -> PollResult:
    """GET `url` with `headers` until it answers 200 (and `accept(body)` is
    true) or `timeout` seconds pass. urllib follows redirects, the headers with
    them. `alive`, when given, is called between attempts: a false answer (the
    app has exited) ends the wait at once.
    """
    start = time.monotonic()
    detail = "no attempt made"
    while True:
        if alive is not None and not alive():
            return PollResult(False, time.monotonic() - start, detail="app exited while waiting")
        try:
            request = urllib.request.Request(url, headers=dict(headers or {}))
            with urllib.request.urlopen(request, timeout=request_timeout) as response:
                body = response.read(65536).decode("utf-8", "replace")
                if response.status != 200:
                    detail = f"HTTP {response.status}"
                elif accept is not None and not accept(body):
                    detail = f"unexpected body: {body.strip()[:200]}"
                else:
                    return PollResult(True, time.monotonic() - start, response.status, body)
        except urllib.error.HTTPError as error:
            detail = f"HTTP {error.code}"
        except (urllib.error.URLError, OSError, ValueError) as error:
            detail = f"{type(error).__name__}: {error}"
        if time.monotonic() - start >= timeout:
            return PollResult(False, time.monotonic() - start, detail=detail)
        time.sleep(interval)


def backend_answers(url, timeout) -> bool:
    """Whether anything answers HTTP at `url`: a refusal (the token-less
    probe gets a 401) counts, a refused or dropped connection does not."""
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_for(read, timeout, interval=0.3, alive=None):
    """Call `read()` until it returns something other than None; None on timeout
    or when the app has exited."""
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if value is not None:
            return value
        if (alive is not None and not alive()) or time.monotonic() >= deadline:
            return None
        time.sleep(interval)


def devtools_port_file(data_root) -> pathlib.Path:
    return pathlib.Path(data_root) / "electron" / "DevToolsActivePort"


def read_devtools_port(data_root) -> int | None:
    """The port Chromium bound for --remote-debugging-port=0 (first line of
    DevToolsActivePort in the user data folder, `<root>/electron`)."""
    try:
        text = devtools_port_file(data_root).read_text()
        return int(text.splitlines()[0])
    except (OSError, ValueError, IndexError):
        return None


def launch_output_path(data_root, relaunch: bool = False) -> pathlib.Path:
    """The app's own output: `launch-output.log`, then `launch-output-N.log`
    for each relaunch on the same data root, so no launch overwrites
    another's."""
    root = pathlib.Path(data_root)
    if not relaunch:
        return root / "launch-output.log"
    number = 2
    while (root / f"launch-output-{number}.log").exists():
        number += 1
    return root / f"launch-output-{number}.log"


def app_log_path(data_root) -> pathlib.Path:
    return pathlib.Path(data_root) / "logs" / "erudi-backend.log"


def app_log_size(data_root) -> int:
    """Where the app log ends now: what a launch started now writes comes after."""
    try:
        return app_log_path(data_root).stat().st_size
    except OSError:
        return 0


def read_app_log(data_root, start: int = 0) -> str:
    """The app log from byte `start` (an earlier launch's lines come before it).
    A log now shorter than `start` was rotated (main.js) since: all of it is
    newer than `start`, and it is read whole."""
    try:
        with open(app_log_path(data_root), "rb") as handle:
            if start > os.fstat(handle.fileno()).st_size:
                start = 0
            handle.seek(start)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def read_backend_port(data_root, start: int = 0) -> int | None:
    """The port named by the last `Backend reported ready on port N` app log
    line written from byte `start`: the backend the app runs now, also after a
    restart during the suite (the inference engine switch)."""
    port = None
    for line in read_app_log(data_root, start).splitlines():
        if READY_MARKER in line:
            tail = line.split(READY_MARKER, 1)[1]
            digits = "".join(ch for ch in tail.split(";")[0] if ch.isdigit())
            port = int(digits) if digits else port
    return port


def health_ok(body: str) -> bool:
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return data.get("status") == "ok" and data.get("db") == "ok"


def is_electron(body: str) -> bool:
    try:
        return "Electron/" in json.loads(body).get("User-Agent", "")
    except ValueError:
        return False


_OUT_OF_TIME = "the DevTools request ran out of time"


class CdpError(Exception):
    """A DevTools call that did not give an answer."""


class PageException(CdpError):
    """The page answered, with an exception: the evaluation threw."""


def _remaining(deadline: float) -> float:
    """Seconds left before `deadline`; CdpError once it has passed."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise CdpError(_OUT_OF_TIME)
    return left


def _ws_send_text(sock, text: str) -> None:
    """One masked text frame (a client must mask, RFC 6455 5.3)."""
    payload = text.encode("utf-8")
    header = bytearray([0x81])
    if len(payload) < 126:
        header.append(0x80 | len(payload))
    elif len(payload) < 1 << 16:
        header.append(0x80 | 126)
        header += len(payload).to_bytes(2, "big")
    else:
        header.append(0x80 | 127)
        header += len(payload).to_bytes(8, "big")
    mask = os.urandom(4)
    sock.sendall(bytes(header) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))


def _read_exact(sock, reader, size: int, deadline: float) -> bytes:
    sock.settimeout(_remaining(deadline))
    data = reader.read(size)
    if data is None or len(data) != size:
        raise CdpError("the DevTools connection closed mid-message")
    return data


def _ws_receive_text(sock, reader, deadline: float) -> str:
    """The next text message, its fragments joined; control frames skipped."""
    parts = []
    total = 0
    while True:
        first, second = _read_exact(sock, reader, 2, deadline)
        opcode = first & 0x0F
        length = second & 0x7F
        if length == 126:
            length = int.from_bytes(_read_exact(sock, reader, 2, deadline), "big")
        elif length == 127:
            length = int.from_bytes(_read_exact(sock, reader, 8, deadline), "big")
        mask = _read_exact(sock, reader, 4, deadline) if second & 0x80 else None
        total += length
        if total > CDP_MESSAGE_MAX_BYTES:
            raise CdpError(f"DevTools message over {CDP_MESSAGE_MAX_BYTES} bytes")
        payload = _read_exact(sock, reader, length, deadline) if length else b""
        if mask:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        if opcode == 0x8:
            raise CdpError("the DevTools connection was closed")
        if opcode in (0x9, 0xA):
            continue  # ping, pong: nothing this one-request client answers
        parts.append(payload)
        if first & 0x80:
            return b"".join(parts).decode("utf-8", "replace")


def cdp_evaluate(
    ws_url: str, expression: str, timeout: float = CDP_REQUEST_SECONDS, await_promise=False
):
    """Evaluate `expression` in a page over its DevTools WebSocket and return
    its value (`returnByValue`; a promise's when `await_promise`), within
    `timeout` seconds in all. Stdlib only: one connection, one request.
    Raises CdpError (PageException when the evaluation threw) or OSError when
    no value comes back."""
    url = urllib.parse.urlsplit(ws_url)
    if url.scheme != "ws" or not url.hostname or not url.port:
        raise CdpError(f"not a DevTools WebSocket URL: {ws_url!r}")
    deadline = time.monotonic() + timeout
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    with socket.create_connection((url.hostname, url.port), timeout=_remaining(deadline)) as sock:
        sock.settimeout(_remaining(deadline))
        sock.sendall(
            (
                f"GET {url.path or '/'} HTTP/1.1\r\n"
                f"Host: {url.hostname}:{url.port}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
        )
        reader = sock.makefile("rb")
        sock.settimeout(_remaining(deadline))
        status = reader.readline(1024)
        if b" 101 " not in status:
            raise CdpError(f"no WebSocket upgrade: {status.decode('latin-1').strip()!r}")
        expected = base64.b64encode(
            hashlib.sha1((key + WEBSOCKET_GUID).encode("ascii")).digest()
        ).decode("ascii")
        accepted = None
        while True:
            sock.settimeout(_remaining(deadline))
            line = reader.readline(8192)
            if line in (b"", b"\r\n", b"\n"):
                break
            name, _, value = line.decode("latin-1").partition(":")
            if name.strip().lower() == "sec-websocket-accept":
                accepted = value.strip()
        if accepted != expected:
            raise CdpError("the WebSocket upgrade did not answer this request's key")
        _ws_send_text(
            sock,
            json.dumps(
                {
                    "id": 1,
                    "method": "Runtime.evaluate",
                    "params": {
                        "expression": expression,
                        "returnByValue": True,
                        "awaitPromise": await_promise,
                    },
                }
            ),
        )
        while True:
            message = json.loads(_ws_receive_text(sock, reader, deadline))
            if not isinstance(message, dict):
                raise CdpError(f"not a DevTools message: {str(message)[:200]}")
            if message.get("id") == 1:
                break
    if "error" in message:
        raise CdpError(f"Runtime.evaluate: {message['error']}")
    answer = message.get("result")
    if not isinstance(answer, dict):
        raise CdpError(f"not a Runtime.evaluate answer: {str(answer)[:200]}")
    if "exceptionDetails" in answer:
        details = answer["exceptionDetails"]
        text = details.get("text") if isinstance(details, dict) else details
        raise PageException(str(text))
    value = answer.get("result")
    return value.get("value") if isinstance(value, dict) else None


def app_page(targets) -> dict | None:
    """The app's window among the DevTools targets: a page with a WebSocket,
    never a DevTools window (`devtools://`), the packaged app's `file://`
    page first, then any other (the dev server's)."""
    if not isinstance(targets, list):
        return None
    pages = [
        t
        for t in targets
        if isinstance(t, dict)
        and t.get("type") == "page"
        and t.get("webSocketDebuggerUrl")
        and not str(t.get("url", "")).startswith("devtools://")
    ]
    pages.sort(key=lambda t: not str(t.get("url", "")).startswith("file://"))
    return pages[0] if pages else None


def window_state(cdp_port: int, timeout: float = CDP_REQUEST_SECONDS) -> dict:
    """What the app's window shows: its URL, its document's state, whether
    `#root` exists, how many elements it holds, and whether it is the app's
    error page. Within `timeout` seconds in all; raises CdpError (or OSError)
    when there is no page to read."""
    deadline = time.monotonic() + timeout
    base = f"http://127.0.0.1:{cdp_port}"
    with urllib.request.urlopen(f"{base}/json/list", timeout=_remaining(deadline)) as response:
        targets = json.loads(response.read())
    page = app_page(targets)
    if page is None:
        raise CdpError("no page target yet")
    state = cdp_evaluate(
        page["webSocketDebuggerUrl"], WINDOW_STATE_EXPRESSION, _remaining(deadline)
    )
    if not isinstance(state, dict):
        raise CdpError(f"unexpected window state: {state!r}")
    return state


def read_session_token(cdp_port: int, timeout: float = CDP_REQUEST_SECONDS) -> str:
    """The launch's session token, read in the app's window (#89). Raises
    CdpError (or OSError) when the window gives none."""
    deadline = time.monotonic() + timeout
    base = f"http://127.0.0.1:{cdp_port}"
    with urllib.request.urlopen(f"{base}/json/list", timeout=_remaining(deadline)) as response:
        targets = json.loads(response.read())
    page = app_page(targets)
    if page is None:
        raise CdpError("no page target")
    token = cdp_evaluate(
        page["webSocketDebuggerUrl"],
        SESSION_TOKEN_EXPRESSION,
        _remaining(deadline),
        await_promise=True,
    )
    if not isinstance(token, str) or not token:
        raise CdpError("the window gave no session token")
    return token


@dataclasses.dataclass
class RenderResult:
    ok: bool
    elapsed: float
    detail: str = ""
    # The window shows the app's error page: its first render crashed.
    crashed: bool = False


def describe_window(
    state: dict | None, detail: str, exception: str | None = None, last_error: str | None = None
) -> str:
    """The last thing seen of a window that did not render, for the error;
    `last_error` is the error of a later read that failed, said after it."""
    if exception is not None:
        seen = f"the page answered with an exception ({exception})"
    elif state is None:
        return f"no page answered ({detail})"
    else:
        root = (
            f"#root holds {state.get('children', 0)} element(s)"
            if state.get("root")
            else "no #root element"
        )
        seen = f"{root}, document {state.get('readyState', '?')}, at {state.get('url', '?')}"
    return f"{seen} (last read: {last_error})" if last_error else seen


def wait_for_render(cdp_port: int, timeout: float, alive=None) -> RenderResult:
    """Read the window until its `#root` holds an element, within `timeout`
    seconds exactly: each read gets what is left of it, at most
    CDP_REQUEST_SECONDS. The app's error page ends the wait at once (it
    stays until a reload). A failure's detail says what the window showed."""
    start = time.monotonic()
    deadline = start + timeout
    state = None
    exception = None
    last_error = None
    detail = "no time left to read the window"
    answered_wrong = False
    while True:
        if alive is not None and not alive():
            return RenderResult(False, time.monotonic() - start, "app exited while waiting")
        left = deadline - time.monotonic()
        if left <= 0:
            return RenderResult(
                False,
                time.monotonic() - start,
                describe_window(state, detail, exception, last_error),
            )
        try:
            state, exception = window_state(cdp_port, min(CDP_REQUEST_SECONDS, left)), None
            last_error = None
            if state.get("crashed"):
                return RenderResult(
                    False,
                    time.monotonic() - start,
                    describe_window(state, "", None),
                    crashed=True,
                )
            if state.get("children", 0) > 0:
                return RenderResult(True, time.monotonic() - start)
            detail = "empty"
        except PageException as error:
            state, exception, last_error = None, str(error), None
        except (CdpError, OSError, ValueError) as error:
            # A read that fails keeps what the previous one saw, its window
            # state or its exception: the last read before the deadline gets
            # what is left of it and can run out of time on a loaded runner,
            # and the failure must still say what the window showed. Its own
            # error follows (`last_error`), so a page that stopped answering
            # does not read as a live one; without an earlier read, it is all,
            # but for a read cut short after one that said what is wrong.
            cut_short = isinstance(error, TimeoutError) or str(error) == _OUT_OF_TIME
            if not (cut_short and answered_wrong):
                detail = f"{type(error).__name__}: {error}"
            answered_wrong = answered_wrong or not cut_short
            last_error = detail if (state is not None or exception is not None) else None
        time.sleep(max(0.0, min(RENDER_POLL_SECONDS, deadline - time.monotonic())))


def process_group_kwargs() -> dict:
    """Popen options that put the app in a group of its own."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


# Win32_Process through CIM, as JSON, start times in milliseconds since the
# epoch: sent with -EncodedCommand, so nothing of it is quoted on the way.
_WINDOWS_LISTING_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$all = @(Get-CimInstance Win32_Process | ForEach-Object {
  $started = $null
  if ($_.CreationDate) { $started = ([DateTimeOffset]$_.CreationDate).ToUnixTimeMilliseconds() }
  [pscustomobject]@{
    pid = [int64]$_.ProcessId
    ppid = [int64]$_.ParentProcessId
    started = $started
    cmd = [string]$_.CommandLine
  }
})
ConvertTo-Json -Compress -InputObject $all
"""
WINDOWS_LISTING_SECONDS = 30


@dataclasses.dataclass(frozen=True)
class WinProc:
    pid: int
    ppid: int
    started: float | None  # seconds since the epoch; None when unreadable
    command: str


def parse_windows_processes(text: str) -> list:
    """The listing script's JSON (an array, or one object); ValueError when
    it is not one."""
    data = json.loads(text)
    entries = [data] if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("the Windows process listing is not a list")
    procs = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pid, ppid, started = entry.get("pid"), entry.get("ppid"), entry.get("started")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (pid, ppid)):
            continue
        readable = isinstance(started, (int, float)) and not isinstance(started, bool)
        procs.append(
            WinProc(pid, ppid, started / 1000 if readable else None, entry.get("cmd") or "")
        )
    if not procs:
        raise ValueError("the Windows process listing parsed to no process")
    return procs


def windows_processes() -> list:
    encoded = base64.b64encode(_WINDOWS_LISTING_SCRIPT.encode("utf-16-le")).decode("ascii")
    argv = ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
    done = subprocess.run(argv, capture_output=True, timeout=WINDOWS_LISTING_SECONDS, check=False)
    if done.returncode != 0:
        stderr = done.stderr.decode("utf-8", "replace").strip()[:300]
        raise OSError(f"powershell exited with code {done.returncode}: {stderr}")
    procs = parse_windows_processes(done.stdout.decode("utf-8", "replace"))
    if not any(p.pid == os.getpid() for p in procs):
        # A script that broke must not pass for a machine without the app.
        raise ValueError("the Windows process listing misses this very process")
    return procs


def windows_descendants(root: WinProc, procs: list) -> tuple:
    """The root's descendants, each started no earlier than its parent, and
    the processes refused: Windows never updates a process's parent pid when
    that parent dies, so an older 'child' (or one whose start time cannot be
    read) names a parent pid reused since, and is not the app's."""
    children = {}
    for proc in procs:
        children.setdefault(proc.ppid, []).append(proc)
    found, refused, queue = [], [], [root]
    while queue:
        parent = queue.pop()
        for child in children.get(parent.pid, []):
            if child in found or child in refused or child.pid == root.pid:
                continue
            if child.started is None or parent.started is None or child.started < parent.started:
                refused.append(child)
                continue
            found.append(child)
            queue.append(child)
    return found, refused


# How far a handle's creation time may sit from the listed start (the
# listing truncates it to the millisecond).
SAME_START_SECONDS = 0.01


def filetime_epoch(high: int, low: int) -> float:
    """A Windows FILETIME (100 ns ticks since 1601-01-01 UTC) in seconds
    since the epoch."""
    return ((high << 32) | low) / 10**7 - 11644473600


def terminate_identified(pid: int, started) -> str:
    """Terminate the process through a handle, only when that handle's
    creation time is the listed start: a pid freed since the listing (the
    app's processes die together, in one job object) may name any process by
    the time of the kill, and a handle pins the process it names. `killed`,
    `gone` (no such process, or exited), `other` (the pid names another
    process now) or `denied`."""
    import ctypes
    from ctypes import wintypes

    kernel32 = _kernel32()
    access = 0x0001 | 0x1000 | 0x00100000  # TERMINATE, QUERY_LIMITED, SYNCHRONIZE
    error_invalid_parameter, error_access_denied, still_active = 87, 5, 259
    handle = kernel32.OpenProcess(access, False, pid)
    if not handle:
        gone = ctypes.get_last_error() == error_invalid_parameter
        return "gone" if gone else "denied"
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return "denied"
        code = wintypes.DWORD()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != still_active:
            return "gone"  # exited; its object outlives it
        created = filetime_epoch(times[0].dwHighDateTime, times[0].dwLowDateTime)
        if started is None or abs(created - started) > SAME_START_SECONDS:
            return "other"
        if kernel32.TerminateProcess(handle, 1):
            return "killed"
        # A process that exits while it is being terminated answers access
        # denied: it is gone, not refused (WAIT_OBJECT_0: it has exited).
        denied = ctypes.get_last_error() == error_access_denied
        return "gone" if denied and kernel32.WaitForSingleObject(handle, 0) == 0 else "denied"
    finally:
        kernel32.CloseHandle(handle)


def _kernel32():
    """kernel32 with the signatures `terminate_identified` calls (a HANDLE
    is pointer-wide: never let ctypes default it to a C int)."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    filetime = ctypes.POINTER(wintypes.FILETIME)
    signatures = {
        "OpenProcess": (wintypes.HANDLE, (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)),
        "GetProcessTimes": (
            wintypes.BOOL,
            (wintypes.HANDLE, filetime, filetime, filetime, filetime),
        ),
        "GetExitCodeProcess": (wintypes.BOOL, (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))),
        "TerminateProcess": (wintypes.BOOL, (wintypes.HANDLE, wintypes.UINT)),
        "WaitForSingleObject": (wintypes.DWORD, (wintypes.HANDLE, wintypes.DWORD)),
        "CloseHandle": (wintypes.BOOL, (wintypes.HANDLE,)),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(kernel32, name)
        function.restype, function.argtypes = restype, argtypes
    return kernel32


def _describe(proc) -> str:
    return f"pid={proc.pid} ppid={proc.ppid} started={proc.started} command={proc.command[:300]}"


def _kill_tree_windows(proc) -> None:
    """Never `taskkill /T`, which follows recorded parent pids alone, and
    never a pid by its number: the app's descendants as one listing shows
    them, each started no earlier than its parent, leaves first, each
    through a handle checked against its listed start (a process already
    gone is skipped); then the app, through the handle this script holds.
    Without a listing, the app alone."""
    try:
        procs = windows_processes()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        log(f"no process listing before the hard kill ({error}): killing the app alone")
        procs = []
    root = next((p for p in procs if p.pid == proc.pid), None)
    try:
        if root is not None:
            found, refused = windows_descendants(root, procs)
            for child in reversed(found):
                outcome = terminate_identified(child.pid, child.started)
                if outcome == "other":
                    log(f"refused a kill, its pid names another process now: {_describe(child)}")
                elif outcome == "denied":
                    log(f"refused a kill, the system denied it: {_describe(child)}")
            for child in refused:
                log(f"refused a tree kill, started before its recorded parent: {_describe(child)}")
    finally:
        proc.kill()  # the app last, through the handle this script holds


def kill_tree(proc) -> None:
    if os.name == "nt":
        _kill_tree_windows(proc)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def close_pages(cdp_port: int) -> None:
    """Close every page target over the DevTools HTTP endpoint.

    On Windows and Linux the last window closing quits the app (main.js,
    `window-all-closed`), which runs its graceful backend shutdown. macOS keeps
    an app alive without a window, so it never uses this.
    """
    if not isinstance(cdp_port, int) or cdp_port <= 0:
        raise ValueError(f"no DevTools port to close pages on: {cdp_port!r}")
    base = f"http://127.0.0.1:{cdp_port}"
    with urllib.request.urlopen(f"{base}/json/list", timeout=CDP_REQUEST_SECONDS) as response:
        targets = json.loads(response.read())
    for target in targets:
        if target.get("type") == "page":
            try:
                with urllib.request.urlopen(
                    f"{base}/json/close/{target['id']}", timeout=CDP_REQUEST_SECONDS
                ):
                    pass
            except OSError:
                # The app may exit while answering its last close request.
                pass


def _taskkill(proc) -> None:
    # No /F: a close request, not a termination (a hard kill would skip the
    # backend's lifespan). No /T: the app alone, whose main process owns the
    # windows and ends its own children; a tree by recorded parent pids could
    # reach a process that only names a pid reused since.
    subprocess.run(
        ["taskkill", "/PID", str(proc.pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _sigterm(proc) -> None:
    # The app's pid only: the process group would take the backend down hard.
    os.kill(proc.pid, signal.SIGTERM)


def shutdown_stages(platform: str, cdp_port: int | None):
    """The graceful ways to ask the app to quit, gentlest first.

    Electron on POSIX turns SIGTERM into app.quit(), hence before-quit. macOS
    has no page-close stage: closing the last window never quits there.
    """
    # Without a DevTools port (the app never published one) there is no page to
    # close: the OS-level stages still run.
    close = [("cdp-close-pages", lambda proc: close_pages(cdp_port))] if cdp_port else []
    if platform == "win32":
        return [*close, ("taskkill", _taskkill)]
    if platform == "darwin":
        return [("sigterm", _sigterm)]
    return [*close, ("sigterm", _sigterm)]


@dataclasses.dataclass
class StopResult:
    stage: str
    graceful: bool
    elapsed: float
    errors: list = dataclasses.field(default_factory=list)


def stop_app(proc, stages, grace: float) -> StopResult:
    """Run each stage, waiting `grace` seconds for the exit after it; kill last."""
    start = time.monotonic()
    errors = []
    if proc.poll() is not None:
        return StopResult("already-exited", True, 0.0)
    for name, action in stages:
        log(f"shutdown stage: {name}")
        try:
            action(proc)
        except Exception as error:  # a stage that cannot run must not stop the ladder
            errors.append(f"{name}: {type(error).__name__}: {error}")
            log(f"shutdown stage {name} failed: {error}")
        try:
            proc.wait(timeout=grace)
            return StopResult(name, True, time.monotonic() - start, errors)
        except subprocess.TimeoutExpired:
            log(f"app still running {grace:g}s after {name}")
    log("app ignored every graceful stage: killing its process tree")
    kill_tree(proc)
    try:
        proc.wait(timeout=KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        errors.append("kill: process still alive after 30s")
    return StopResult("kill", False, time.monotonic() - start, errors)


def leftover_postmasters(data_root) -> list:
    """`postmaster.pid` files left under the data root (PostgreSQL removes its own
    on a clean stop)."""
    return sorted(pathlib.Path(data_root).rglob("postmaster.pid"))


def suite_line(result: dict) -> str | None:
    """The command's outcome, or None when no command was given."""
    if not result.get("command"):
        return None
    elapsed = result.get("command_seconds")
    took = f" in {elapsed:.1f} s" if elapsed is not None else ""
    if result.get("command_timed_out"):
        return f"- Suite: timed out{took}"
    code = result.get("command_exit")
    if code is None:
        return "- Suite: not run"  # the errors below say why
    return f"- Suite: passed{took}" if code == 0 else f"- Suite: failed (exit {code}){took}"


def _seconds(result, key):
    return f"{result[key]:.1f} s" if result.get(key) is not None else "not reached"


def render_launch_summary(
    result: dict, title: str = "Packaged app launch", gate: bool = False
) -> str:
    """The first part of the job summary, written before the command runs.
    An advisory run (the full-app smoke's Linux leg) says so; a gating one
    (`--gate`: the smoke's Windows leg, the macOS job of a release) does not."""
    lines = [
        f"### {title} ({result.get('os', '?')}{'' if gate else ', advisory'})",
        "",
        f"- Launched: {'yes' if result.get('launched') else 'no'}",
        f"- Time to /json/version: {_seconds(result, 'cdp_seconds')}",
        f"- Window rendered: {_seconds(result, 'render_seconds')}",
        f"- Backend health: {_seconds(result, 'health_seconds')}"
        + (f" (port {result['health_port']})" if result.get("health_port") else ""),
    ]
    return "\n".join(lines) + "\n"


def render_close_summary(result: dict) -> str:
    """The last part: the command's outcome, the close, the errors."""
    lines = [""]
    suite = suite_line(result)
    if suite:
        lines.append(suite)
    lines += [
        f"- Clean shutdown: {'yes' if result.get('shutdown_clean') else 'no'}"
        + (
            f" (stage {result['shutdown_stage']}, {result['shutdown_seconds']:.1f} s)"
            if result.get("shutdown_stage")
            else ""
        ),
        f"- Graceful backend stop logged: {'yes' if result.get('backend_stop_logged') else 'no'}",
    ]
    if result.get("leftover_postmasters"):
        lines.append(f"- Leftover postmaster.pid: {', '.join(result['leftover_postmasters'])}")
    for error in result.get("errors", []):
        lines.append(f"- Error: {error}")
    return "\n".join(lines) + "\n"


def render_summary(result: dict, title: str = "Packaged app launch", gate: bool = False) -> str:
    """The whole job summary: launch facts, the command's outcome, the close."""
    return render_launch_summary(result, title, gate) + render_close_summary(result)


def _start_xvfb():
    """Start Xvfb on a display it picks itself (-displayfd); return (proc, display)."""
    xvfb = shutil.which("Xvfb")
    if not xvfb:
        raise RuntimeError("Xvfb is not installed (apt-get install xvfb)")
    read_fd, write_fd = os.pipe()
    proc = subprocess.Popen(
        [xvfb, "-displayfd", str(write_fd), "-screen", "0", "1280x1024x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        pass_fds=(write_fd,),
    )
    os.close(write_fd)
    try:
        ready, _, _ = select.select([read_fd], [], [], XVFB_START_SECONDS)
        number = os.read(read_fd, 32).decode().strip() if ready else ""
    finally:
        os.close(read_fd)
    if not number.isdigit():
        proc.kill()
        raise RuntimeError(
            f"Xvfb gave no display number within {XVFB_START_SECONDS}s (exit {proc.poll()})"
        )
    return proc, f":{number}"


def _tail(path: pathlib.Path, lines: int = 60) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(unreadable)"


def _write(path, text, mode) -> None:
    if path:
        with open(path, mode, encoding="utf-8") as handle:
            handle.write(text)


def _check_launch(proc, started, data_root, args, result) -> None:
    """Steps 1 and 2: the DevTools endpoint, then the backend's health."""
    alive = lambda: proc.poll() is None  # noqa: E731
    port = wait_for(lambda: read_devtools_port(data_root), args.cdp_timeout, alive=alive)
    if port is None:
        result["errors"].append("DevToolsActivePort never appeared")
        log("DevToolsActivePort never appeared")
    else:
        result["cdp_port"] = port
        left = max(1.0, args.cdp_timeout - (time.monotonic() - started))
        cdp = poll_http(f"http://127.0.0.1:{port}/json/version", left, alive=alive)
        if cdp.ok and not is_electron(cdp.body):
            cdp.ok, cdp.detail = False, f"not an Electron user agent: {cdp.body.strip()[:200]}"
        if cdp.ok:
            result["cdp_seconds"] = round(time.monotonic() - started, 1)
            log(f"/json/version answered on {port} at +{result['cdp_seconds']}s")
            left = args.cdp_timeout - (time.monotonic() - started)
            render = wait_for_render(port, left, alive=alive)
            if render.ok:
                result["render_seconds"] = round(time.monotonic() - started, 1)
                log(f"the window rendered at +{result['render_seconds']}s")
            else:
                if render.crashed:
                    message = (
                        "the window shows the app's error page: its first render "
                        f"crashed ({render.detail}); the error is in the app log"
                    )
                else:
                    message = (
                        f"the window never rendered: no element in #root "
                        f"{args.cdp_timeout:g}s after the launch ({render.detail})"
                    )
                result["errors"].append(message)
                log(message)
        else:
            result["errors"].append(f"/json/version: {cdp.detail}")
            log(f"/json/version FAILED: {cdp.detail}")

    start = result.get("app_log_start", 0)
    backend_port = wait_for(
        lambda: read_backend_port(data_root, start), args.health_timeout, alive=alive
    )
    if backend_port is None:
        result["errors"].append(f"app log never said '{READY_MARKER}N'")
        log(f"app log never said '{READY_MARKER}N'")
        return
    cdp_port = result.get("cdp_port")
    try:
        if cdp_port is None:
            raise CdpError("no DevTools endpoint")
        token = read_session_token(cdp_port)
    except (CdpError, OSError, ValueError) as error:
        # Never the token itself: the error names what failed to give it.
        message = f"backend health: no session token from the window ({error})"
        result["errors"].append(message)
        log(message)
        return
    health = poll_http(
        f"http://127.0.0.1:{backend_port}{HEALTH_PATH}",
        args.health_poll_timeout,
        alive=alive,
        accept=health_ok,
        headers={SESSION_HEADER: token},
    )
    if health.ok:
        result["health_seconds"] = round(time.monotonic() - started, 1)
        result["health_port"] = backend_port
        log(f"backend health ok on {backend_port} at +{result['health_seconds']}s")
    else:
        result["errors"].append(f"backend health: {health.detail}")
        log(f"backend health FAILED: {health.detail}")


def _check_shutdown(proc, data_root, args, result) -> None:
    """Step 3: close the app, then look for what it must not leave behind."""
    stages = shutdown_stages(PLATFORM, result.get("cdp_port") or read_devtools_port(data_root))
    stop = stop_app(proc, stages, args.grace)
    result["shutdown_stage"] = stop.stage
    result["shutdown_seconds"] = round(stop.elapsed, 1)
    result["errors"].extend(stop.errors)
    log(f"app closed through {stop.stage} in {stop.elapsed:.1f}s (graceful={stop.graceful})")

    start = result.get("app_log_start", 0)
    result["backend_stop_logged"] = STOP_MARKER in read_app_log(data_root, start)
    log(f"'{STOP_MARKER}' in the app log: {result['backend_stop_logged']}")

    backend_gone = True
    # The backend the app named last: a restart during the suite may have
    # moved it to another port than the one the launch checked.
    last_port = read_backend_port(data_root, start) or result.get("health_port")
    if last_port:
        url = f"http://127.0.0.1:{last_port}{HEALTH_PATH}"
        deadline = (
            time.monotonic() + BACKEND_GONE_WAIT_SECONDS
        )  # the backend's own moment to release the port
        while backend_answers(url, BACKEND_PROBE_SECONDS) and time.monotonic() < deadline:
            time.sleep(1)
        backend_gone = not backend_answers(url, BACKEND_PROBE_SECONDS)
        if not backend_gone:
            result["errors"].append("backend still answers after the app exited")
    leftovers = leftover_postmasters(data_root)
    result["leftover_postmasters"] = [str(p) for p in leftovers]
    if leftovers:
        result["errors"].append("postmaster.pid left behind")
    if not result["backend_stop_logged"]:
        result["errors"].append(f"app log lacks '{STOP_MARKER}': the graceful path did not run")
    result["shutdown_clean"] = (
        stop.graceful and backend_gone and not leftovers and result["backend_stop_logged"]
    )


def control_dir(data_root) -> pathlib.Path:
    """The mocks' control directory (holds, journals), created here so the
    suite can watch it before a mock first runs."""
    control = pathlib.Path(data_root) / "mock-control"
    control.mkdir(parents=True, exist_ok=True)
    return control


def e2e_environment(
    data_root, hf_endpoint, repo_root=REPO_ROOT, python=sys.executable, platform=None
) -> dict:
    """The end-to-end environment (`--e2e`) for an app under `data_root`.

    On Windows and Linux the app runs a llama.cpp engine: the chat seam starts
    the inference mock in llama mode and the embedding seam the embedding
    double, both with `python` (it must import `tokenizers` for the double:
    the build venv does). On macOS (`platform`, this machine's by default) it
    runs the MLX engine, the one a Mac user gets: the processor engine is not
    forced, and the MLX seams run the inference mock, in its mlx mode for the
    chat and its mlx-embeddings mode for the knowledge base, inside the
    frozen MLX child. `ERUDI_E2E_ENGINE` tells the suite which engine it
    drives. `hf_endpoint` is the Hugging Face mock's (`start_hf_mock`), which
    serves the published model catalog too.
    """
    repo_root = pathlib.Path(repo_root)
    env = {
        "ERUDI_MOCK_CONTROL_DIR": str(control_dir(data_root)),
        "HF_ENDPOINT": hf_endpoint,
        MOCK_CATALOG_URL: f"{hf_endpoint}/catalog",
        # Never the credential store of the computer the suite runs on.
        MOCK_KEYRING: str(pathlib.Path(data_root).resolve() / "mock-keyring.json"),
        "ERUDI_DISABLE_AUTOUPDATE": "1",
        E2E_MCP_SERVER: json.dumps([python, str(repo_root / MCP_SERVER)]),
    }
    if (platform or PLATFORM) == "darwin":
        env[MOCK_MLX_SERVER] = str(repo_root / MOCK_SERVER)
        env[MOCK_MLX_EMBEDDER] = str(repo_root / MOCK_SERVER)
        env["ERUDI_FORCE_CPU"] = ""
        env[E2E_ENGINE] = "mlx"
    else:
        env[MOCK_INFERENCE_ARGV] = json.dumps([python, str(repo_root / MOCK_SERVER)])
        env[MOCK_EMBEDDER_ARGV] = json.dumps([python, str(repo_root / EMBEDDING_DOUBLE)])
        env[E2E_ENGINE] = "llama"
    return env


def start_hf_mock(data_root, repo_root=REPO_ROOT, python=sys.executable) -> tuple:
    """Start the Hugging Face mock for an app under `data_root`: (process,
    endpoint). Its fixtures go to `<data root>/hf-mock`; its port file, its
    output (`hf-mock.log`) and its journal to the control directory.
    RuntimeError when it is not listening within HF_MOCK_START_SECONDS."""
    control = control_dir(data_root)
    port_file = control / "hf-mock.port"
    # A relaunch finds the earlier mock's port file: this mock writes its own.
    port_file.unlink(missing_ok=True)
    with open(control / "hf-mock.log", "ab") as output:
        proc = subprocess.Popen(
            [
                python,
                str(pathlib.Path(repo_root) / HF_MOCK),
                "--fixtures-dir",
                str(pathlib.Path(data_root) / "hf-mock"),
                "--port",
                "0",
                "--port-file",
                str(port_file),
            ],
            env={**os.environ, "ERUDI_MOCK_CONTROL_DIR": str(control)},
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        )

    def read_port():
        try:
            return int(port_file.read_text(encoding="ascii"))
        except (OSError, ValueError):
            return None

    try:
        port = wait_for(read_port, HF_MOCK_START_SECONDS, alive=lambda: proc.poll() is None)
    except BaseException:
        stop_hf_mock(proc)
        raise
    if port is None:
        stop_hf_mock(proc)
        raise RuntimeError(
            f"not listening within {HF_MOCK_START_SECONDS:g}s"
            f" (exit {proc.poll()}; see {control / 'hf-mock.log'})"
        )
    return proc, f"http://127.0.0.1:{port}"


def stop_hf_mock(proc) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=HF_MOCK_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=KILL_WAIT_SECONDS)


def run_command(command, env, cwd, timeout) -> tuple:
    """Run `command` to its end or `timeout`; (exit code or None, timed out, seconds).

    Its output goes to this script's own, so the CI log shows it in place.
    `command[0]` is resolved on PATH first: on Windows a bare `node` or `npx`
    is not found by CreateProcess otherwise.
    """
    executable = shutil.which(command[0], path=env.get("PATH")) or command[0]
    started = time.monotonic()
    proc = subprocess.Popen(
        [executable, *command[1:]],
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        **process_group_kwargs(),
    )
    try:
        code = proc.wait(timeout=timeout)
        return code, False, time.monotonic() - started
    except subprocess.TimeoutExpired:
        log(f"command still running after {timeout:g}s: stopping it")
        _stop_command(proc)
        return None, True, time.monotonic() - started
    except BaseException:
        # An interrupt: the command's own group gets no terminal signal.
        with uninterrupted():
            _stop_command(proc)
        raise


def _stop_command(proc) -> None:
    kill_tree(proc)
    try:
        proc.wait(timeout=KILL_WAIT_SECONDS)
    except subprocess.TimeoutExpired:
        log(f"command still alive {KILL_WAIT_SECONDS}s after the kill")


def _run_suite(data_root, env, args, result) -> None:
    """Between the launch and the close: the command, with the app's ports."""
    if (
        result["cdp_seconds"] is None
        or result["render_seconds"] is None
        or result["health_seconds"] is None
    ):
        log("the app did not come up: the command is not run")
        return
    suite_env = {
        **env,
        "ERUDI_E2E_CDP_PORT": str(result["cdp_port"]),
        "ERUDI_E2E_BACKEND_PORT": str(result["health_port"]),
        "ERUDI_E2E_DATA_ROOT": str(data_root),
    }
    if args.summary_file:
        # The suite appends its tests to the job summary as they end, between
        # the launch facts written above and the close facts written after.
        suite_env["ERUDI_E2E_SUMMARY_FILE"] = str(args.summary_file)
    log(f"running: {' '.join(args.command)}")
    try:
        code, timed_out, elapsed = run_command(
            args.command, suite_env, args.command_cwd, args.command_timeout
        )
    except OSError as error:
        result["errors"].append(f"command: {error}")
        log(f"command could not start: {error}")
        return
    result["command_exit"] = code
    result["command_timed_out"] = timed_out
    result["command_seconds"] = round(elapsed, 1)
    if timed_out:
        result["errors"].append(f"command timed out after {args.command_timeout:g}s")
    log(f"command ended: exit {code} in {elapsed:.1f}s (timed out: {timed_out})")


def suite_ok(result: dict) -> bool:
    return not result.get("command") or result.get("command_exit") == 0


def run(args) -> dict:
    result = {
        "os": {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}.get(
            sys.platform, sys.platform
        ),
        "launched": False,
        "relaunch": bool(args.relaunch),
        # Where the app log ended when the app started: the launch's own
        # lines (ready, stop) come after it.
        "app_log_start": 0,
        "cdp_port": None,
        "cdp_seconds": None,
        "render_seconds": None,
        "health_seconds": None,
        "health_port": None,
        "shutdown_clean": False,
        "shutdown_stage": None,
        "shutdown_seconds": None,
        "backend_stop_logged": False,
        "leftover_postmasters": [],
        "hf_endpoint": None,
        "command": args.command or None,
        "command_exit": None,
        "command_seconds": None,
        "command_timed_out": False,
        "errors": [],
    }
    data_root = pathlib.Path(args.data_root).resolve()
    if args.relaunch and not (data_root.is_dir() and any(data_root.iterdir())):
        message = f"data root {data_root} holds no earlier launch: --relaunch needs one"
        result["errors"].append(message)
        log(message)
        return result
    if args.e2e and not args.relaunch and data_root.is_dir() and any(data_root.iterdir()):
        # The specs assume a first launch: an earlier run's data would change
        # what they see (the welcome dialog, the installed models, the log).
        message = f"data root {data_root} is not empty: --e2e needs a fresh one (a first launch)"
        result["errors"].append(message)
        log(message)
        return result
    data_root.mkdir(parents=True, exist_ok=True)
    hf_mock = None
    try:
        if args.e2e:
            try:
                hf_mock, result["hf_endpoint"] = start_hf_mock(data_root)
            except (RuntimeError, OSError) as error:
                message = f"Hugging Face mock: {error}"
                result["errors"].append(message)
                log(message)
                return result
            log(f"Hugging Face mock up on {result['hf_endpoint']}")
        return _launch(args, data_root, result)
    finally:
        if hf_mock is not None:
            with uninterrupted():
                stop_hf_mock(hf_mock)


def _launch(args, data_root, result) -> dict:
    """The app's launch, the command and the close, once the data root (and,
    with --e2e, the Hugging Face mock) is ready."""
    output_log = launch_output_path(data_root, args.relaunch)

    env = dict(os.environ)
    env["ERUDI_DATA_ROOT"] = str(data_root)
    if args.e2e:
        # The run is what the specs assume (mocked, offline, no updater, the
        # engine of the OS): these values replace the caller's. The log names
        # the variable, never the value it replaced (an endpoint or an argv
        # may carry a token).
        for name, value in e2e_environment(data_root, result["hf_endpoint"]).items():
            if env.get(name) not in (None, value):
                log(f"{name} overridden for the end-to-end run")
            env[name] = value
    env.setdefault("ERUDI_FORCE_CPU", "1")  # no GPU on the runner
    env.setdefault("ERUDI_LOG_LEVEL", "DEBUG")

    xvfb = None
    if args.xvfb:
        try:
            xvfb, display = _start_xvfb()
            env["DISPLAY"] = display
            log(f"Xvfb up on {display}")
        except (RuntimeError, OSError) as error:
            result["errors"].append(f"xvfb: {error}")
            return result

    command = [args.exe, *args.arg, "--remote-debugging-port=0"]
    if PLATFORM == "darwin":
        # Chromium reads its cookie key from the login keychain; an item an
        # Erudi signed otherwise created makes macOS ask, and until the prompt
        # is answered the window sends no request and the app ignores SIGTERM.
        command.append(MOCK_KEYCHAIN_SWITCH)
    proc = None
    try:
        # Only this launch's files and lines count: Chromium writes its port
        # file anew, and an earlier launch's lines stay before `app_log_start`.
        # A port file the OS will not remove fails the launch, with a result.
        try:
            devtools_port_file(data_root).unlink(missing_ok=True)
        except OSError as error:
            message = f"{devtools_port_file(data_root)} could not be removed: {error}"
            result["errors"].append(message)
            log(message)
            return result
        result["app_log_start"] = app_log_size(data_root)
        log(f"launching: {' '.join(command)}")
        log(f"ERUDI_DATA_ROOT={data_root}")
        with open(output_log, "wb") as sink:
            try:
                started = time.monotonic()
                proc = subprocess.Popen(
                    command,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    **process_group_kwargs(),
                )
            except OSError as error:
                result["errors"].append(f"launch: {error}")
                return result
        result["launched"] = True
        log(f"app started, pid {proc.pid}")
        _check_launch(proc, started, data_root, args, result)
        # The launch facts reach the job summary now: a step cut by its timeout
        # during the suite or the close still shows them.
        _write(args.summary_file, render_launch_summary(result, args.summary_title, args.gate), "a")
        result["launch_summary_written"] = True
        if args.command:
            _run_suite(data_root, env, args, result)
    finally:
        with uninterrupted():
            if proc is not None:
                _check_shutdown(proc, data_root, args, result)
            if xvfb is not None:
                xvfb.terminate()
                try:
                    xvfb.wait(timeout=XVFB_STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    xvfb.kill()
    if result["errors"] or not suite_ok(result):
        log("--- app output (tail) ---")
        print(_tail(output_log), flush=True)
        for log_file in sorted(data_root.glob("logs/*.log")):
            log(f"--- {log_file.name} (tail) ---")
            print(_tail(log_file, 40), flush=True)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exe", help="the packaged app's executable")
    parser.add_argument("--arg", action="append", default=[], help="extra argument for the app")
    parser.add_argument("--data-root", required=True, help="throwaway ERUDI_DATA_ROOT")
    parser.add_argument(
        "--cdp-timeout",
        type=float,
        default=DEFAULT_CDP_TIMEOUT_SECONDS,
        help="seconds, from the launch, for /json/version to answer and then the window to render",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=DEFAULT_HEALTH_TIMEOUT_SECONDS,
        help="seconds, from the launch, for the app log to name the backend port",
    )
    parser.add_argument(
        "--health-poll-timeout",
        type=float,
        default=DEFAULT_HEALTH_POLL_TIMEOUT_SECONDS,
        help="seconds, once the port is named, for /erudi/health/ to answer status and db ok",
    )
    parser.add_argument(
        "--grace",
        type=float,
        default=default_grace(),
        help="seconds to wait after each quit request (default: Electron's own wait + margin)",
    )
    parser.add_argument("--xvfb", action="store_true", help="start Xvfb and set DISPLAY (Linux)")
    parser.add_argument(
        "--e2e",
        action="store_true",
        help="start the app in the end-to-end environment (seams armed, offline, no updater)",
    )
    parser.add_argument(
        "--relaunch",
        action="store_true",
        help="with --e2e: start the app again on a data root an earlier launch used",
    )
    parser.add_argument("--summary-file", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    parser.add_argument("--summary-title", default="Packaged app launch")
    parser.add_argument(
        "--gate",
        action="store_true",
        help="the run gates (the smoke's Windows leg, the macOS job of a release): the summary does not say advisory",
    )
    parser.add_argument("--result-file")
    parser.add_argument("--command-cwd", help="working directory of the command after --")
    parser.add_argument(
        "--command-timeout",
        type=float,
        default=DEFAULT_COMMAND_TIMEOUT_SECONDS,
        help="seconds before the command after -- is stopped",
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    # Everything after the first `--` is the command run while the app is up.
    command = []
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1 :]
    args = parser.parse_args(argv)
    if args.relaunch and not args.e2e:
        parser.error("--relaunch is a second end-to-end launch: it needs --e2e")
    args.command = command

    result = run(args)
    ok = (
        result["launched"]
        and result["cdp_seconds"] is not None
        and result["render_seconds"] is not None
        and result["health_seconds"] is not None
        and result["shutdown_clean"]
        and suite_ok(result)
    )
    print(render_summary(result, args.summary_title, args.gate), flush=True)
    if result.get("launch_summary_written"):
        _write(args.summary_file, render_close_summary(result), "a")
    else:
        _write(args.summary_file, render_summary(result, args.summary_title, args.gate), "a")
    _write(args.result_file, json.dumps(result, indent=2), "w")
    log("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    interrupt_on_signals()
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("interrupted")
        sys.exit(130)
