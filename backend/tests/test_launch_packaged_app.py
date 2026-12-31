"""scripts/ci/launch_packaged_app.py: launch, poll and close the packaged app.

The script runs on the hosted runners (app-build-smoke.yml); what can be proved
without a runner is proved here: the polling and timeout logic against a local
fake HTTP server, the real shutdown stages against fake apps (one that exits on
`GET /json/close/<id>`, one that exits on SIGTERM), and the workflow's shape.
"""

import http.server
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request

import pytest
import yaml

from tests._helpers import LoopbackHTTPServer

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "launch_packaged_app", _ROOT / "scripts" / "ci" / "launch_packaged_app.py"
)
launch = importlib.util.module_from_spec(_SPEC)
sys.modules["launch_packaged_app"] = launch
_SPEC.loader.exec_module(launch)

pytestmark = pytest.mark.unit


class _Server:
    """A local HTTP server whose routes are a dict path -> (status, body, headers)."""

    def __init__(self, routes):
        self.routes = routes
        routes_ref = routes

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                status, body, headers = routes_ref.get(self.path, (404, b"", {}))
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.httpd = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_poll_returns_as_soon_as_the_endpoint_answers():
    with _Server({"/json/version": (200, b'{"Browser": "Chrome/1"}', {})}) as srv:
        result = launch.poll_http(f"http://127.0.0.1:{srv.port}/json/version", timeout=5)
    assert result.ok
    assert result.status == 200
    assert "Chrome/1" in result.body
    assert result.elapsed < 5


def test_poll_follows_redirects():
    routes = {
        "/erudi/health": (307, b"", {"Location": "/erudi/health/"}),
        "/erudi/health/": (200, b'{"status": "ok"}', {}),
    }
    with _Server(routes) as srv:
        result = launch.poll_http(f"http://127.0.0.1:{srv.port}/erudi/health", timeout=5)
    assert result.ok


def test_poll_retries_until_the_endpoint_comes_up():
    routes = {}
    with _Server(routes) as srv:
        threading.Timer(0.6, lambda: routes.update({"/up": (200, b"ok", {})})).start()
        result = launch.poll_http(f"http://127.0.0.1:{srv.port}/up", timeout=10, interval=0.1)
    assert result.ok
    assert result.elapsed >= 0.5


def test_poll_times_out_on_a_server_that_keeps_failing():
    with _Server({"/x": (503, b"", {})}) as srv:
        started = time.monotonic()
        result = launch.poll_http(f"http://127.0.0.1:{srv.port}/x", timeout=1, interval=0.1)
    assert not result.ok
    assert "503" in result.detail
    assert 0.9 <= time.monotonic() - started < 5


def test_poll_times_out_when_nothing_listens():
    result = launch.poll_http("http://127.0.0.1:1/json/version", timeout=1, interval=0.1)
    assert not result.ok
    assert result.detail


def test_poll_gives_up_at_once_when_the_app_has_already_exited():
    started = time.monotonic()
    result = launch.poll_http("http://127.0.0.1:1/x", timeout=30, interval=0.1, alive=lambda: False)
    assert not result.ok
    assert "exited" in result.detail
    assert time.monotonic() - started < 5


def test_poll_rejects_a_body_the_caller_does_not_accept():
    body = b'{"status": "ok", "db": "recovering"}'
    with _Server({"/erudi/health/": (200, body, {})}) as srv:
        result = launch.poll_http(
            f"http://127.0.0.1:{srv.port}/erudi/health/",
            timeout=1,
            interval=0.1,
            accept=launch.health_ok,
        )
    assert not result.ok
    assert "recovering" in result.detail


def test_wait_for_returns_the_value_or_none():
    values = iter([None, None, 7])
    assert launch.wait_for(lambda: next(values), 5, interval=0.01) == 7
    assert launch.wait_for(lambda: None, 0.1, interval=0.01) is None
    assert launch.wait_for(lambda: None, 5, interval=0.01, alive=lambda: False) is None


def test_health_needs_both_status_and_db_ok():
    assert launch.health_ok('{"status": "ok", "db": "ok"}')
    assert not launch.health_ok('{"status": "ok", "db": "failed"}')
    assert not launch.health_ok('{"status": "error", "db": "ok"}')
    assert not launch.health_ok('{"status": "ok"}')
    assert not launch.health_ok("not json")


def test_is_electron_reads_the_user_agent():
    assert launch.is_electron('{"User-Agent": "Mozilla/5.0 Chrome/1 Electron/30.1 Safari"}')
    assert not launch.is_electron('{"User-Agent": "Mozilla/5.0 Chrome/1 Safari"}')
    assert not launch.is_electron("nope")


def test_backend_port_is_the_last_ready_line_of_the_app_log(tmp_path):
    assert launch.read_backend_port(tmp_path) is None
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "erudi-backend.log").write_text(
        "[t] Backend process spawned with PID: 1\n"
        "[t] Backend reported ready on port 27182; confirming health...\n"
        "[t] Backend reported ready on port 27185; confirming health...\n"
    )
    assert launch.read_backend_port(tmp_path) == 27185


def test_the_app_log_read_is_the_one_the_app_writes(tmp_path):
    """A contract with the table main.js is held to: renaming or moving the
    app log on either side alone fails."""
    table = json.loads(
        (_ROOT / "backend" / "tests" / "fixtures" / "runtime_paths_layout.json").read_text(
            encoding="utf-8"
        )
    )
    assert launch.app_log_path(tmp_path) == tmp_path / "logs" / table["app_log_file"]


def test_devtools_port_comes_from_the_electron_user_data_folder(tmp_path):
    assert launch.read_devtools_port(tmp_path) is None
    (tmp_path / "electron").mkdir()
    (tmp_path / "electron" / "DevToolsActivePort").write_text("41234\n/devtools/browser/abc\n")
    assert launch.read_devtools_port(tmp_path) == 41234


def test_script_grace_outlasts_electrons_own_backend_wait():
    """An escalation inside Electron's wait would cut the backend's shutdown short."""
    budget = json.loads(
        (_ROOT / "backend/tests/fixtures/shutdown_budget.json").read_text(encoding="utf-8")
    )
    electron_seconds = budget["electron"]["backend_shutdown_grace_ms"] / 1000
    assert launch.GRACE_MARGIN_SECONDS > 0
    assert launch.default_grace() >= electron_seconds + launch.GRACE_MARGIN_SECONDS


_STDIN_QUIT = "import sys\nsys.stdin.readline()\n"
_DEAF = "import time\nwhile True:\n    time.sleep(0.1)\n"


def _spawn(code):
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **launch.process_group_kwargs(),
    )


def _write_quit(proc):
    proc.stdin.write(b"quit\n")
    proc.stdin.flush()


def test_stop_app_reports_a_graceful_exit_and_the_stage_that_worked():
    proc = _spawn(_STDIN_QUIT)
    stages = [("noop", lambda p: None), ("stdin-quit", _write_quit)]
    result = launch.stop_app(proc, stages, grace=30)
    assert result.graceful
    assert result.stage == "stdin-quit"
    assert proc.poll() is not None


def test_stop_app_never_escalates_when_the_first_stage_works():
    proc = _spawn(_STDIN_QUIT)
    called = []
    stages = [("first", _write_quit), ("second", lambda p: called.append("second"))]
    result = launch.stop_app(proc, stages, grace=30)
    assert result.stage == "first"
    assert called == []


def test_stop_app_kills_a_child_that_ignores_every_stage():
    proc = _spawn(_DEAF)
    result = launch.stop_app(proc, [("noop", lambda p: None)], grace=0.5)
    assert not result.graceful
    assert result.stage == "kill"
    assert proc.poll() is not None


# Windows keeps a process's ParentProcessId when its parent dies, so an older
# process can name a pid the app was given since: the hard kill follows start
# times, never `taskkill /T`, and never a pid by its number (the app's
# processes share a kill-on-close job object: a pid one kill frees may name a
# new process by the next). Fakes: the listing, the kill through a handle and
# the OS name; the Windows-only tests below run the real ones.
_ME = {"pid": os.getpid(), "ppid": 1, "started": 1, "cmd": "python launch_packaged_app.py"}
_WINDOWS_LISTING = json.dumps(
    [
        _ME,
        {"pid": 600, "ppid": 1, "started": 1_000_000, "cmd": "Erudi.exe"},
        {"pid": 601, "ppid": 600, "started": 1_005_000, "cmd": "Erudi.exe --type=gpu"},
        {"pid": 602, "ppid": 601, "started": 1_006_000, "cmd": "backend.exe"},
        {"pid": 650, "ppid": 600, "started": 500_000, "cmd": "Runner.Worker.exe"},
        {"pid": 651, "ppid": 650, "started": 500_100, "cmd": "conhost.exe"},
        {"pid": 652, "ppid": 600, "started": None, "cmd": None},
    ]
)


class _HeldApp:
    pid = 600

    def __init__(self, killed):
        self.killed = killed

    def kill(self):
        self.killed.append("app, through its handle")


def _windows(monkeypatch, listing, outcome="killed"):
    """The Windows branch of kill_tree: the listing faked, every command
    recorded (none may be a kill), each kill through a handle recorded."""
    commands, killed = [], []

    def run(argv, **kwargs):
        commands.append(argv)
        assert argv[0] == "powershell", f"a kill by pid number: {argv}"
        if listing is None:
            return subprocess.CompletedProcess(argv, 1, stdout=b"", stderr=b"denied")
        return subprocess.CompletedProcess(argv, 0, stdout=listing.encode(), stderr=b"")

    def terminate(pid, started):
        killed.append(pid)
        return outcome

    monkeypatch.setattr(launch.subprocess, "run", run)
    monkeypatch.setattr(launch, "terminate_identified", terminate, raising=False)
    monkeypatch.setattr(launch.os, "name", "nt")
    return commands, killed


def test_the_windows_hard_kill_spares_a_process_older_than_its_recorded_parent(monkeypatch, capsys):
    commands, killed = _windows(monkeypatch, _WINDOWS_LISTING)
    launch.kill_tree(_HeldApp(killed))
    # Leaves first, the app last through the handle this script holds.
    assert killed == [602, 601, "app, through its handle"]
    out = capsys.readouterr().out
    assert "pid=650 ppid=600" in out and "Runner.Worker.exe" in out
    assert "pid=652 ppid=600" in out


def test_the_windows_hard_kill_reports_a_pid_that_names_another_process(monkeypatch, capsys):
    _, killed = _windows(monkeypatch, _WINDOWS_LISTING, outcome="other")
    launch.kill_tree(_HeldApp(killed))
    assert "another process now: pid=602" in capsys.readouterr().out


def test_the_windows_hard_kill_reaches_the_app_even_when_a_descendant_s_kill_fails(monkeypatch):
    _, killed = _windows(monkeypatch, _WINDOWS_LISTING)

    def failing(pid, started):
        raise OSError("kernel32 unavailable")

    monkeypatch.setattr(launch, "terminate_identified", failing)
    with pytest.raises(OSError):
        launch.kill_tree(_HeldApp(killed))
    assert killed == ["app, through its handle"]


def test_the_windows_hard_kill_without_a_listing_kills_the_app_alone(monkeypatch, capsys):
    _, killed = _windows(monkeypatch, None)
    launch.kill_tree(_HeldApp(killed))
    assert killed == ["app, through its handle"]
    assert "no process listing" in capsys.readouterr().out


def test_a_windows_listing_that_misses_this_process_is_no_listing(monkeypatch, capsys):
    """A script that broke (wrong field, wrong encoding) must not pass for an
    empty machine: the app is then killed alone, and the log says why."""
    others = json.dumps([e for e in json.loads(_WINDOWS_LISTING) if e["pid"] != os.getpid()])
    _, killed = _windows(monkeypatch, others)
    launch.kill_tree(_HeldApp(killed))
    assert killed == ["app, through its handle"]
    assert "misses this very process" in capsys.readouterr().out


def test_the_windows_listing_is_parsed():
    procs = launch.parse_windows_processes(_WINDOWS_LISTING)
    assert procs[1] == launch.WinProc(600, 1, 1000.0, "Erudi.exe")
    assert procs[-1] == launch.WinProc(652, 600, None, "")
    (one,) = launch.parse_windows_processes('{"pid": 7, "ppid": 1, "started": 5, "cmd": "x"}')
    assert one.pid == 7
    with pytest.raises(ValueError):
        launch.parse_windows_processes("not json")


def test_a_windows_creation_time_reads_as_milliseconds_since_the_epoch():
    ticks = (1_800_000_000 + 11644473600) * 10**7 + 2_500_000  # +0.25 s
    assert launch.filetime_epoch(ticks >> 32, ticks & 0xFFFFFFFF) == 1_800_000_000.25


@pytest.mark.skipif(os.name != "nt", reason="the real PowerShell listing and process handles")
def test_the_real_windows_listing_and_handle_kill():
    import psutil

    procs = launch.windows_processes()
    (me,) = [p for p in procs if p.pid == os.getpid()]
    assert me.started == pytest.approx(psutil.Process().create_time(), abs=0.01)
    child = _spawn(_DEAF)
    try:
        procs = launch.windows_processes()
        (root,) = [p for p in procs if p.pid == child.pid]
        found, _ = launch.windows_descendants(root, procs)
        leaf = (found or [root])[-1]  # a venv's python.exe starts the base interpreter
        assert launch.terminate_identified(leaf.pid, leaf.started + 5) == "other"
        assert psutil.pid_exists(leaf.pid), "a handle whose creation time differs was terminated"
        assert launch.terminate_identified(leaf.pid, leaf.started) == "killed"
    finally:
        launch.kill_tree(child)
        child.wait(timeout=30)


def test_stop_app_survives_a_stage_that_raises():
    proc = _spawn(_STDIN_QUIT)

    def boom(p):
        raise OSError("no such tool")

    result = launch.stop_app(proc, [("broken", boom), ("stdin-quit", _write_quit)], grace=30)
    assert result.graceful
    assert result.stage == "stdin-quit"
    assert any("broken" in e for e in result.errors)


def test_stop_app_on_an_already_exited_app():
    proc = _spawn("pass")
    proc.wait(timeout=60)
    result = launch.stop_app(proc, [("noop", lambda p: None)], grace=1)
    assert result.graceful
    assert result.stage == "already-exited"


def test_stage_order_per_platform_and_no_application_name_is_ever_targeted():
    assert [n for n, _ in launch.shutdown_stages("darwin", 1)] == ["sigterm"]
    assert [n for n, _ in launch.shutdown_stages("linux", 1)] == ["cdp-close-pages", "sigterm"]
    assert [n for n, _ in launch.shutdown_stages("win32", 1)] == ["cdp-close-pages", "taskkill"]
    assert "osascript" not in pathlib.Path(launch.__file__).read_text(encoding="utf-8")


def test_windows_taskkill_stage_asks_politely(monkeypatch):
    seen = []
    monkeypatch.setattr(launch.subprocess, "run", lambda cmd, **kw: seen.append(cmd))
    proc = type("P", (), {"pid": 4242})()
    dict(launch.shutdown_stages("win32", 1))["taskkill"](proc)
    # No /F: a close request. No /T: the app alone (Electron's main process
    # owns its windows and ends its own children); a tree by recorded parent
    # pids could reach a process that only names a reused pid.
    assert seen == [["taskkill", "/PID", "4242"]]


def test_close_pages_over_plain_http_closes_every_page_target():
    closed = []
    targets = [
        {"id": "A", "type": "page"},
        {"id": "W", "type": "service_worker"},
        {"id": "B", "type": "page"},
    ]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/json/list":
                body = json.dumps(targets).encode()
            else:
                closed.append(self.path)
                body = b"Target is closing"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        launch.close_pages(httpd.server_address[1])
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert closed == ["/json/close/A", "/json/close/B"]


def test_leftovers_finds_a_postmaster_pid_under_the_data_root(tmp_path):
    assert launch.leftover_postmasters(tmp_path) == []
    pg = tmp_path / "data" / "postgres"
    pg.mkdir(parents=True)
    (pg / "postmaster.pid").write_text("123\n")
    assert launch.leftover_postmasters(tmp_path) == [pg / "postmaster.pid"]


def test_summary_states_each_fact_the_workflow_publishes():
    text = launch.render_summary(
        {
            "os": "Linux",
            "launched": True,
            "cdp_seconds": 4.2,
            "render_seconds": 5.0,
            "health_seconds": 31.0,
            "health_port": 27182,
            "shutdown_clean": True,
            "shutdown_stage": "sigterm",
            "shutdown_seconds": 6.5,
            "backend_stop_logged": True,
            "leftover_postmasters": [],
            "errors": [],
        }
    )
    assert "Launched: yes" in text
    assert "/json/version: 4.2 s" in text
    assert "Window rendered: 5.0 s" in text
    assert "Backend health: 31.0 s" in text
    assert "Clean shutdown: yes" in text
    assert "Graceful backend stop logged: yes" in text
    failed = launch.render_summary({"os": "Linux", "launched": False, "errors": ["boom"]})
    assert "Launched: no" in failed
    assert "Window rendered: not reached" in failed
    assert "Clean shutdown: no" in failed
    assert "boom" in failed


def test_run_reports_a_launch_that_cannot_start(tmp_path):
    summary = tmp_path / "summary.md"
    code = launch.main(
        [
            str(tmp_path / "does-not-exist"),
            "--data-root",
            str(tmp_path / "root"),
            "--summary-file",
            str(summary),
        ]
    )
    assert code == 1
    assert "Launched: no" in summary.read_text(encoding="utf-8")


# A stand-in for the packaged app: two HTTP servers (DevTools, backend health),
# the files Electron and main.js write, and a quit trigger chosen by FAKE_MODE:
# close = GET /json/close/<id>, sigterm = SIGTERM, deaf = nothing but a kill.
# Its page answers `Runtime.evaluate` over a DevTools WebSocket with the window
# FAKE_WINDOW names: rendered (the default), blank, late (rendered from
# FAKE_RENDER_DELAY seconds after its first read), crashed (the app's error page),
# throws (the evaluation raises), garbage (a message that is not an object).
# Its preload bridge gives the launch's session token (FAKE_SESSION_TOKEN) to
# an awaited `getSessionToken()`, and its backend answers 401 without it.
# Each window it serves is appended to `<root>/window-reads.txt`. Its target
# list puts a DevTools window first, as an open DevTools would.
_FAKE_APP = """
import base64, hashlib, http.server, json, os, pathlib, signal, socketserver, sys, threading, time
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
root = pathlib.Path(os.environ["ERUDI_DATA_ROOT"])
mode = os.environ["FAKE_MODE"]
TOKEN = os.environ.get("FAKE_SESSION_TOKEN", "f" * 43)
(root / "logs").mkdir(parents=True, exist_ok=True)
(root / "electron").mkdir(parents=True, exist_ok=True)
applog = root / "logs" / "erudi-backend.log"
def say(message):
    with open(applog, "a") as handle:
        handle.write(message + "\\n")
quit_event = threading.Event()
def reply(handler, payload):
    body = json.dumps(payload).encode()
    handler.send_response(200)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
first_read = []
def window():
    kind = os.environ.get("FAKE_WINDOW", "rendered")
    first_read.append(time.monotonic())
    late = time.monotonic() - first_read[0] >= float(os.environ.get("FAKE_RENDER_DELAY", "2"))
    rendered = kind in ("rendered", "crashed") or (kind == "late" and late)
    state = {"url": "file:///app/index.html", "readyState": "complete", "root": True,
             "children": 1 if rendered else 0, "crashed": kind == "crashed"}
    with open(root / "window-reads.txt", "a") as handle:
        handle.write(f"{state['children']}\\n")
    return state
def frame(payload, opcode=0x1, fin=True):
    body = payload.encode()
    first = (0x80 if fin else 0) | opcode
    size = bytes([len(body)]) if len(body) < 126 else bytes([126]) + len(body).to_bytes(2, "big")
    return bytes([first]) + size + body
def evaluate(handler):
    key = handler.headers["Sec-WebSocket-Key"]
    accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
    handler.send_response(101)
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", accept)
    handler.end_headers()
    handler.close_connection = True
    first, second = handler.rfile.read(2)
    length = second & 0x7F
    if length == 126:
        length = int.from_bytes(handler.rfile.read(2), "big")
    mask = handler.rfile.read(4)
    request = json.loads(bytes(b ^ mask[i % 4] for i, b in enumerate(handler.rfile.read(length))))
    assert request["method"] == "Runtime.evaluate" and request["params"]["returnByValue"]
    if "getSessionToken" in request["params"]["expression"]:
        # The preload bridge answers a promise: read only when awaited.
        assert request["params"].get("awaitPromise") is True
        result = {"result": {"type": "string", "value": TOKEN}}
    elif os.environ.get("FAKE_WINDOW") == "throws":
        result = {"result": {"type": "object"}, "exceptionDetails": {"text": "Uncaught"}}
    else:
        result = {"result": {"type": "object", "value": window()}}
    answer = json.dumps({"id": request["id"], "result": result})
    if os.environ.get("FAKE_WINDOW") == "garbage":
        answer = json.dumps([1, 2])
    # An event first, as DevTools may send one, then the answer in two
    # fragments around a ping.
    handler.wfile.write(frame(json.dumps({"method": "Runtime.executionContextCreated"})))
    handler.wfile.write(frame(answer[:10], fin=False))
    handler.wfile.write(frame("", opcode=0x9))
    handler.wfile.write(frame(answer[10:], opcode=0x0))
    handler.wfile.flush()
class Cdp(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/json/version":
            reply(self, {"Browser": "Chrome/1", "User-Agent": "Mozilla/5.0 Electron/30.0"})
        elif self.path == "/json/list":
            base = f"ws://127.0.0.1:{self.server.server_address[1]}/devtools/page"
            reply(self, [
                {"id": "D1", "type": "page", "url": "devtools://devtools/bundled/x.html",
                 "webSocketDebuggerUrl": f"{base}/D1"},
                {"id": "P1", "type": "page", "url": "file:///app/index.html",
                 "webSocketDebuggerUrl": f"{base}/P1"},
            ])
        elif self.path == "/devtools/page/P1":
            evaluate(self)
        elif self.path == "/json/close/P1":
            reply(self, "closing")
            if mode == "close":
                quit_event.set()
    def log_message(self, *a):
        pass
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        # The backend refuses every request without the launch's token (#89).
        if self.headers.get("X-Erudi-Session") != TOKEN:
            body = json.dumps({"success": False, "error": {"type": "SESSION_TOKEN_REQUIRED"}})
            self.send_response(401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())
            return
        reply(self, {"status": "ok", "db": os.environ.get("FAKE_DB", "ok")})
    def log_message(self, *a):
        pass
assert "--remote-debugging-port=0" in sys.argv
# What the app was started with, for the tests of the end-to-end environment.
(root / "app-env.json").write_text(
    json.dumps({k: v for k, v in os.environ.items() if k.startswith(("ERUDI_", "HF_ENDPOINT"))})
)
(root / "app-argv.json").write_text(json.dumps(sys.argv[1:]))
# Signal handlers first: the port files are the readiness signal, and a test
# may signal the app the moment it sees them.
if mode == "sigterm":
    signal.signal(signal.SIGTERM, lambda *a: quit_event.set())
if mode == "deaf" and hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
class Server(http.server.HTTPServer):
    def server_bind(self):
        # No reverse DNS lookup: see tests/_helpers.py, _NoReverseLookup.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
cdp = Server(("127.0.0.1", 0), Cdp)
health = Server(("127.0.0.1", 0), Health)
for server in (cdp, health):
    threading.Thread(target=server.serve_forever, daemon=True).start()
import time
time.sleep(float(os.environ.get("FAKE_PUBLISH_DELAY", "0")))
(root / "electron" / "DevToolsActivePort").write_text(f"{cdp.server_address[1]}\\n/devtools/x\\n")
say(f"Backend reported ready on port {health.server_address[1]}; confirming health...")
quit_event.wait()
if not os.environ.get("FAKE_SILENT"):
    say("Stopping backend process before quit...")
cdp.shutdown()
health.shutdown()
"""


def _fake_app(tmp_path, mode):
    app = tmp_path / "fake_app.py"
    app.write_text(_FAKE_APP)
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    env = {**os.environ, "ERUDI_DATA_ROOT": str(root), "FAKE_MODE": mode}
    proc = subprocess.Popen(
        [sys.executable, str(app), "--remote-debugging-port=0"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **launch.process_group_kwargs(),
    )
    return proc, root


def _published_port(root):
    # A cold interpreter on a loaded runner can take far longer than a second to
    # publish its port: wait generously, and never carry on with a missing one.
    port = launch.wait_for(lambda: launch.read_devtools_port(root), 90)
    assert port is not None, "the fake app never published its DevTools port"
    return port


def _reap(proc):
    if proc.poll() is None:
        launch.kill_tree(proc)
        proc.wait(timeout=10)


def test_the_window_is_read_over_the_page_s_devtools_websocket(tmp_path):
    proc, root = _fake_app(tmp_path, "close")
    try:
        state = launch.window_state(_published_port(root))
    finally:
        _reap(proc)
    assert state == {
        "url": "file:///app/index.html",
        "readyState": "complete",
        "root": True,
        "children": 1,
        "crashed": False,
    }


def test_the_render_wait_returns_once_the_window_holds_an_element(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WINDOW", "late")
    monkeypatch.setenv("FAKE_RENDER_DELAY", "2")
    proc, root = _fake_app(tmp_path, "close")
    try:
        result = launch.wait_for_render(_published_port(root), 60)
    finally:
        _reap(proc)
    assert result.ok, result.detail
    # It read the window empty first, then waited for it.
    reads = (root / "window-reads.txt").read_text().split()
    assert reads[0] == "0" and reads[-1] == "1"


def test_a_window_that_stays_empty_is_reported_with_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WINDOW", "blank")
    proc, root = _fake_app(tmp_path, "close")
    try:
        # Long enough for a loaded Windows runner to answer a first read.
        result = launch.wait_for_render(_published_port(root), 3)
    finally:
        _reap(proc)
    assert not result.ok
    # A last read that ran out of time adds its error after what was seen.
    assert result.detail.startswith(
        "#root holds 0 element(s), document complete, at file:///app/index.html"
    )


def test_a_read_that_runs_out_of_time_keeps_what_the_window_showed(monkeypatch):
    # The last read before the deadline gets what is left of the bound and can
    # run out of time on a loaded runner: the failure still says what the
    # earlier read saw, not "no page answered".
    reads = iter(
        [
            {
                "root": True,
                "children": 0,
                "readyState": "complete",
                "url": "file:///app/index.html",
            },
            launch.CdpError("the DevTools request ran out of time"),
        ]
    )

    def window_state(port, timeout):
        read = next(reads, None)
        if read is None:
            time.sleep(timeout)
            raise launch.CdpError("the DevTools request ran out of time")
        if isinstance(read, Exception):
            raise read
        return read

    monkeypatch.setattr(launch, "window_state", window_state)
    monkeypatch.setattr(launch, "RENDER_POLL_SECONDS", 0.05)
    result = launch.wait_for_render(1, 0.5)
    assert not result.ok
    assert result.detail == (
        "#root holds 0 element(s), document complete, at file:///app/index.html"
        " (last read: CdpError: the DevTools request ran out of time)"
    )


def test_a_read_that_runs_out_of_time_keeps_the_exception_the_page_answered(monkeypatch):
    def window_state(port, timeout):
        if not hasattr(window_state, "done"):
            window_state.done = True
            raise launch.PageException("Uncaught")
        time.sleep(timeout)
        raise launch.CdpError("the DevTools request ran out of time")

    monkeypatch.setattr(launch, "window_state", window_state)
    monkeypatch.setattr(launch, "RENDER_POLL_SECONDS", 0.05)
    result = launch.wait_for_render(1, 0.5)
    assert not result.ok
    assert result.detail == (
        "the page answered with an exception (Uncaught)"
        " (last read: CdpError: the DevTools request ran out of time)"
    )


def test_an_evaluation_that_throws_is_no_render(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WINDOW", "throws")
    proc, root = _fake_app(tmp_path, "close")
    try:
        result = launch.wait_for_render(_published_port(root), 3)
    finally:
        _reap(proc)
    assert not result.ok
    assert result.detail.startswith("the page answered with an exception (Uncaught)")


def test_a_message_that_is_not_an_object_is_a_failed_read(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_WINDOW", "garbage")
    proc, root = _fake_app(tmp_path, "close")
    try:
        result = launch.wait_for_render(_published_port(root), 3)
    finally:
        _reap(proc)
    assert not result.ok
    assert result.detail == "no page answered (CdpError: not a DevTools message: [1, 2])"


def test_a_last_read_cut_short_does_not_hide_what_was_wrong(monkeypatch):
    errors = [launch.CdpError("not a DevTools message: [1, 2]")]

    def window_state(port, timeout):
        time.sleep(0.01)
        raise errors.pop() if errors else launch.CdpError(launch._OUT_OF_TIME)

    monkeypatch.setattr(launch, "window_state", window_state)
    monkeypatch.setattr(launch, "RENDER_POLL_SECONDS", 0.05)
    result = launch.wait_for_render(1, 0.3)
    assert result.detail == "no page answered (CdpError: not a DevTools message: [1, 2])"


def test_the_app_s_error_page_is_no_render_and_ends_the_wait(tmp_path, monkeypatch):
    # AppErrorBoundary's page fills #root as the app does: a first render that
    # crashed must not read as a window that rendered.
    monkeypatch.setenv("FAKE_WINDOW", "crashed")
    proc, root = _fake_app(tmp_path, "close")
    try:
        started = time.monotonic()
        result = launch.wait_for_render(_published_port(root), 60)
    finally:
        _reap(proc)
    assert not result.ok and result.crashed
    assert time.monotonic() - started < 30
    assert result.detail == "#root holds 1 element(s), document complete, at file:///app/index.html"


def test_the_expression_looks_for_the_boundary_s_test_id():
    boundary = (_ROOT / "frontend/src/components/AppErrorBoundary.jsx").read_text(encoding="utf-8")
    assert 'APP_ERROR_BOUNDARY_TEST_ID = "app-error-boundary"' in boundary
    assert launch.ERROR_PAGE_SELECTOR == '[data-testid="app-error-boundary"]'
    assert launch.ERROR_PAGE_SELECTOR in launch.WINDOW_STATE_EXPRESSION


def test_the_render_wait_keeps_to_its_bound_when_devtools_does_not_answer():
    # A DevTools endpoint that accepts and never answers: each read gets what
    # is left of the bound, not a request timeout of its own.
    import socket

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        started = time.monotonic()
        result = launch.wait_for_render(listener.getsockname()[1], 1.0)
        elapsed = time.monotonic() - started
    assert not result.ok
    assert elapsed < 2.0, elapsed


def test_the_app_s_page_is_its_file_page_never_a_devtools_window():
    devtools = {"type": "page", "url": "devtools://x", "webSocketDebuggerUrl": "ws://h:1/d"}
    dev = {"type": "page", "url": "http://localhost:3000/", "webSocketDebuggerUrl": "ws://h:1/a"}
    packaged = {"type": "page", "url": "file:///x/index.html", "webSocketDebuggerUrl": "ws://h:1/p"}
    worker = {"type": "service_worker", "url": "file:///w.js", "webSocketDebuggerUrl": "ws://h:1/w"}
    assert launch.app_page([devtools, dev, packaged]) is packaged
    assert launch.app_page([devtools, dev]) is dev
    assert launch.app_page([devtools, worker]) is None
    assert launch.app_page([{"type": "page", "url": "file:///x"}]) is None  # no WebSocket
    assert launch.app_page({"not": "a list"}) is None


def test_the_render_wait_gives_up_at_once_when_the_app_has_exited():
    started = time.monotonic()
    result = launch.wait_for_render(1, 30, alive=lambda: False)
    assert not result.ok
    assert "exited" in result.detail
    assert time.monotonic() - started < 5


def test_the_render_wait_names_a_devtools_endpoint_that_does_not_answer():
    result = launch.wait_for_render(1, 0.5)
    assert not result.ok
    assert result.detail.startswith("no page answered (")


def test_only_a_devtools_websocket_url_is_evaluated():
    for url in ("http://127.0.0.1:9222/devtools/page/P1", "ws:///devtools/page/P1", "nope"):
        with pytest.raises(launch.CdpError):
            launch.cdp_evaluate(url, "1")


def test_page_close_stage_quits_an_app_that_exits_on_json_close(tmp_path):
    proc, root = _fake_app(tmp_path, "close")
    try:
        port = _published_port(root)
        result = launch.stop_app(proc, launch.shutdown_stages("linux", port), grace=60)
    finally:
        _reap(proc)
    assert result.graceful
    assert result.stage == "cdp-close-pages"
    assert launch.STOP_MARKER in launch.read_app_log(root)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a hard kill on Windows")
def test_sigterm_stage_quits_an_app_that_exits_on_sigterm(tmp_path):
    proc, root = _fake_app(tmp_path, "sigterm")
    try:
        port = _published_port(root)
        result = launch.stop_app(proc, launch.shutdown_stages("darwin", port), grace=60)
    finally:
        _reap(proc)
    assert result.graceful
    assert result.stage == "sigterm"
    assert launch.STOP_MARKER in launch.read_app_log(root)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a hard kill on Windows")
def test_linux_ladder_falls_through_to_sigterm_when_page_close_does_not_quit(tmp_path):
    proc, root = _fake_app(tmp_path, "sigterm")  # ignores /json/close
    try:
        port = _published_port(root)
        result = launch.stop_app(proc, launch.shutdown_stages("linux", port), grace=20)
    finally:
        _reap(proc)
    assert result.graceful
    assert result.stage == "sigterm"


def test_no_stage_is_built_around_a_missing_devtools_port():
    assert [n for n, _ in launch.shutdown_stages("linux", None)] == ["sigterm"]
    assert [n for n, _ in launch.shutdown_stages("win32", None)] == ["taskkill"]
    assert [n for n, _ in launch.shutdown_stages("darwin", None)] == ["sigterm"]
    with pytest.raises(ValueError):
        launch.close_pages(None)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a hard kill on Windows")
def test_ladder_quits_an_app_whose_port_is_not_published_yet(tmp_path, monkeypatch):
    """The race: the app is asked to quit before it wrote DevToolsActivePort."""
    monkeypatch.setenv("FAKE_PUBLISH_DELAY", "3")
    proc, root = _fake_app(tmp_path, "sigterm")
    try:
        assert launch.read_devtools_port(root) is None  # not published yet
        stages = launch.shutdown_stages("linux", launch.read_devtools_port(root))
        launch_log = []
        result = launch.stop_app(proc, stages, grace=30)
        launch_log.extend(result.errors)
    finally:
        _reap(proc)
    assert result.graceful
    assert result.stage == "sigterm"
    assert launch_log == []  # no stage failed on a "None" port


def _run_main(
    tmp_path,
    monkeypatch,
    mode,
    platform="linux",
    grace="60",
    health_poll="60",
    extra=(),
    command=(),
    **env,
):
    for key, value in {"FAKE_MODE": mode, **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(launch, "PLATFORM", platform)
    app = tmp_path / "fake_app.py"
    app.write_text(_FAKE_APP)
    result_file = tmp_path / "result.json"
    summary = tmp_path / "summary.md"
    code = launch.main(
        [
            sys.executable,
            "--arg",
            str(app),
            "--data-root",
            str(tmp_path / "root"),
            "--summary-file",
            str(summary),
            "--result-file",
            str(result_file),
            # Ceilings only: the script returns as soon as the fake app signals
            # readiness (its files), so a cold interpreter on a loaded runner
            # (35 s seen on macos-15) costs time, never a failure.
            "--cdp-timeout",
            "180",
            "--health-timeout",
            "180",
            "--health-poll-timeout",
            health_poll,
            "--grace",
            grace,
            *extra,
            *(["--", *command] if command else []),
        ]
    )
    return code, json.loads(result_file.read_text(encoding="utf-8")), summary


def test_run_waits_for_an_app_that_publishes_its_ports_late(tmp_path, monkeypatch):
    code, result, _ = _run_main(tmp_path, monkeypatch, "close", FAKE_PUBLISH_DELAY="4")
    assert code == 0, result
    assert result["cdp_seconds"] >= 4


def test_run_closes_a_fake_app_through_the_page_close_path(tmp_path, monkeypatch):
    code, result, summary = _run_main(tmp_path, monkeypatch, "close")
    assert code == 0, result
    assert result["launched"] and result["shutdown_clean"]
    assert result["shutdown_stage"] == "cdp-close-pages"
    assert result["backend_stop_logged"]
    assert result["health_port"] and result["cdp_port"]
    assert result["render_seconds"] is not None
    assert "Window rendered: " in summary.read_text(encoding="utf-8")
    assert "Clean shutdown: yes" in summary.read_text(encoding="utf-8")


def test_a_window_that_never_renders_fails_the_launch_and_skips_the_command(tmp_path, monkeypatch):
    # A blank window is the app not coming up: the backend may be healthy and
    # the DevTools endpoint answer, the user still sees nothing. The wait is
    # cut to 2 s here; its bound in a run is --cdp-timeout from the launch.
    wait = launch.wait_for_render
    monkeypatch.setattr(
        launch, "wait_for_render", lambda port, timeout, alive=None: wait(port, 2, alive)
    )
    command, seen = _command(tmp_path)
    code, result, summary = _run_main(
        tmp_path, monkeypatch, "close", command=command, FAKE_WINDOW="blank"
    )
    assert code == 1
    assert result["render_seconds"] is None
    assert result["cdp_seconds"] is not None and result["health_seconds"] is not None
    assert result["command_exit"] is None
    assert not seen.exists()
    [error] = [e for e in result["errors"] if "never rendered" in e]
    assert error == (
        "the window never rendered: no element in #root 180s after the launch "
        "(#root holds 0 element(s), document complete, at file:///app/index.html)"
    )
    text = summary.read_text(encoding="utf-8")
    assert "Window rendered: not reached" in text
    assert error in text
    # The app is still closed the normal way.
    assert result["shutdown_clean"]


def test_a_window_on_the_error_page_fails_the_launch_and_skips_the_command(tmp_path, monkeypatch):
    command, seen = _command(tmp_path)
    code, result, summary = _run_main(
        tmp_path, monkeypatch, "close", command=command, FAKE_WINDOW="crashed"
    )
    assert code == 1
    assert result["render_seconds"] is None
    assert not seen.exists()
    [error] = [e for e in result["errors"] if "error page" in e]
    assert error == (
        "the window shows the app's error page: its first render crashed "
        "(#root holds 1 element(s), document complete, at file:///app/index.html); "
        "the error is in the app log"
    )
    assert error in summary.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a hard kill on Windows")
def test_run_closes_a_fake_app_through_sigterm_on_macos(tmp_path, monkeypatch):
    code, result, _ = _run_main(tmp_path, monkeypatch, "sigterm", platform="darwin")
    assert code == 0, result
    assert result["shutdown_stage"] == "sigterm"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_run_fails_when_the_app_only_dies_by_kill(tmp_path, monkeypatch):
    code, result, _ = _run_main(tmp_path, monkeypatch, "deaf", platform="darwin", grace="1")
    assert code == 1
    assert result["shutdown_stage"] == "kill"
    assert not result["shutdown_clean"]


def test_run_fails_when_the_graceful_backend_stop_is_not_logged(tmp_path, monkeypatch):
    code, result, _ = _run_main(tmp_path, monkeypatch, "close", FAKE_SILENT="1")
    assert code == 1
    assert not result["shutdown_clean"]
    assert any("graceful path did not run" in e for e in result["errors"])


def test_run_fails_when_the_database_is_not_ok(tmp_path, monkeypatch):
    code, result, _ = _run_main(tmp_path, monkeypatch, "close", health_poll="3", FAKE_DB="failed")
    assert code == 1
    assert result["health_seconds"] is None
    assert any("unexpected body" in e for e in result["errors"])


def _smoke_steps():
    data = yaml.safe_load(
        (_ROOT / ".github/workflows/app-build-smoke.yml").read_text(encoding="utf-8")
    )
    return next(iter(data["jobs"].values()))["steps"]


def _step(steps, step_id):
    (step,) = [s for s in steps if s.get("id") == step_id]
    return step


def _launch_step(steps):
    return _step(steps, "launch-app")


def test_workflow_launches_the_app_advisory_and_before_the_windows_update():
    steps = _smoke_steps()
    names = [s.get("name") for s in steps]
    step = _launch_step(steps)
    assert step["continue-on-error"] is True
    assert step["timeout-minutes"] == 15
    assert "if" not in step  # every leg: macOS, Windows, Linux
    here = names.index(step["name"])
    assert here < names.index("Update over v1.1.2")
    assert names.index("Build packaged app (unsigned, no publish)") < here


def _uploads_after(steps, step_id):
    return [
        s
        for s in steps
        if str(s.get("uses", "")).startswith("actions/upload-artifact")
        and f"steps.{step_id}.outcome" in str(s.get("if", ""))
    ]


def test_workflow_uploads_the_launch_logs_on_failure_for_seven_days_without_gating():
    steps = _smoke_steps()
    step = _launch_step(steps)
    (upload,) = _uploads_after(steps, step["id"])
    assert upload["with"]["retention-days"] == 7
    assert upload["continue-on-error"] is True
    assert step["id"] in upload["if"]
    assert "failure" in upload["if"]


def test_workflow_linux_prepares_xvfb_and_checks_the_executable():
    run = _launch_step(_smoke_steps())["run"]
    assert "apt-get update" in run
    assert 'test -x "$APP"' in run


# ── The suite run while the app is up (frontend/e2e, plan #739 §3.5) ─────────

# Stands in for `playwright test`: records what it saw, then exits with argv[2].
_COMMAND = """
import json, os, pathlib, sys
root = pathlib.Path(os.environ["ERUDI_E2E_DATA_ROOT"])
app_log = (root / "logs" / "erudi-backend.log").read_text()
seen = {k: v for k, v in os.environ.items() if k.startswith(("ERUDI_", "HF_ENDPOINT"))}
seen["cwd"] = os.getcwd()
seen["app_was_stopping"] = "Stopping backend process" in app_log
if os.environ.get("ERUDI_E2E_DATA_ROOT") and "127.0.0.1:" in os.environ.get("HF_ENDPOINT", ""):
    import urllib.request
    with urllib.request.urlopen(os.environ["HF_ENDPOINT"] + "/api/agent-harnesses", timeout=10) as r:
        seen["hf_answer"] = json.loads(r.read())
summary = os.environ.get("ERUDI_E2E_SUMMARY_FILE")
seen["summary_so_far"] = pathlib.Path(summary).read_text() if summary else None
pathlib.Path(sys.argv[1]).write_text(json.dumps(seen))
sys.exit(int(sys.argv[2]))
"""


def _command(tmp_path, exit_code=0):
    script = tmp_path / "suite.py"
    script.write_text(_COMMAND)
    seen = tmp_path / "seen.json"
    return [sys.executable, str(script), str(seen), str(exit_code)], seen


def test_run_runs_the_command_while_the_app_is_up_and_hands_it_the_ports(tmp_path, monkeypatch):
    command, seen_file = _command(tmp_path)
    cwd = tmp_path / "suite-cwd"
    cwd.mkdir()
    code, result, summary = _run_main(
        tmp_path, monkeypatch, "close", extra=["--command-cwd", str(cwd)], command=command
    )
    assert code == 0, result
    assert result["command_exit"] == 0
    assert result["shutdown_clean"]
    seen = json.loads(seen_file.read_text())
    assert seen["ERUDI_E2E_CDP_PORT"] == str(result["cdp_port"])
    assert seen["ERUDI_E2E_BACKEND_PORT"] == str(result["health_port"])
    assert seen["ERUDI_E2E_DATA_ROOT"] == str((tmp_path / "root").resolve())
    assert pathlib.Path(seen["cwd"]).resolve() == cwd.resolve()
    assert seen["app_was_stopping"] is False  # the app closes after the suite, not before
    assert "Suite: passed" in summary.read_text(encoding="utf-8")


def test_the_summary_is_written_as_the_run_goes(tmp_path, monkeypatch):
    # The launch facts are in the job summary before the suite starts, the
    # suite appends to the same file, the close facts come last: a step cut by
    # its timeout still shows how far it got.
    command, seen_file = _command(tmp_path)
    code, result, summary = _run_main(tmp_path, monkeypatch, "close", command=command)
    assert code == 0, result
    seen = json.loads(seen_file.read_text())
    assert seen["ERUDI_E2E_SUMMARY_FILE"] == str(summary)
    so_far = seen["summary_so_far"]
    assert "Launched: yes" in so_far and "Backend health:" in so_far
    assert "Suite:" not in so_far and "Clean shutdown" not in so_far
    text = summary.read_text(encoding="utf-8")
    assert text.startswith(so_far)
    assert text.count("### ") == 1
    assert text.index("Suite: passed") > len(so_far)
    assert "Clean shutdown: yes" in text[len(so_far) :]


def test_run_fails_when_the_command_fails_and_still_closes_the_app(tmp_path, monkeypatch):
    command, _ = _command(tmp_path, exit_code=3)
    code, result, summary = _run_main(tmp_path, monkeypatch, "close", command=command)
    assert code == 1
    assert result["command_exit"] == 3
    assert result["shutdown_clean"]
    assert "Suite: failed (exit 3)" in summary.read_text(encoding="utf-8")


def test_command_is_not_run_when_the_app_never_came_up(tmp_path, monkeypatch):
    command, seen_file = _command(tmp_path)
    code, result, summary = _run_main(
        tmp_path, monkeypatch, "close", health_poll="3", command=command, FAKE_DB="failed"
    )
    assert code == 1
    assert result["command_exit"] is None
    assert not seen_file.exists()
    text = summary.read_text(encoding="utf-8")
    assert "Suite: not run" in text
    assert text.count("### ") == 1


def test_a_command_that_outlives_its_timeout_is_stopped(tmp_path, monkeypatch):
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(120)\n")
    started = time.monotonic()
    code, result, summary = _run_main(
        tmp_path,
        monkeypatch,
        "close",
        extra=["--command-timeout", "2"],
        command=[sys.executable, str(script)],
    )
    assert code == 1
    assert result["command_timed_out"] is True
    assert result["shutdown_clean"]
    assert time.monotonic() - started < 90
    assert "Suite: timed out" in summary.read_text(encoding="utf-8")


def test_the_command_timeout_default_leaves_room_for_the_launch_and_the_close():
    # scripts/ci/run_e2e_suite.py holds the whole worst case to the step's
    # timeout (test_run_e2e_suite.py); the suite's own bound sits under it.
    assert launch.DEFAULT_COMMAND_TIMEOUT_SECONDS == 480


def test_without_a_command_the_launch_alone_decides(tmp_path, monkeypatch):
    code, result, summary = _run_main(tmp_path, monkeypatch, "close")
    assert code == 0, result
    assert result["command_exit"] is None
    assert "Suite:" not in summary.read_text(encoding="utf-8")


def test_the_e2e_environment_arms_the_seams_with_the_checkout_doubles(tmp_path):
    from src.core import build_flags

    env = launch.e2e_environment(
        tmp_path, "http://127.0.0.1:4242", launch.REPO_ROOT, "/venv/bin/python", "linux"
    )
    # The names the backend reads (one source: src/core/build_flags.py).
    assert launch.MOCK_INFERENCE_ARGV == build_flags.MOCK_INFERENCE_ARGV
    assert launch.MOCK_EMBEDDER_ARGV == build_flags.MOCK_EMBEDDER_ARGV
    assert launch.MOCK_MLX_SERVER == build_flags.MOCK_MLX_SERVER
    assert launch.MOCK_MLX_EMBEDDER == build_flags.MOCK_MLX_EMBEDDER
    assert launch.MOCK_CATALOG_URL == build_flags.MOCK_CATALOG_URL
    assert launch.MOCK_KEYRING == build_flags.MOCK_KEYRING
    # The secrets go to a file of the data root, which a relaunch finds again.
    assert env[build_flags.MOCK_KEYRING] == str(tmp_path.resolve() / "mock-keyring.json")
    # Nor does the catalog refresh reach GitHub.
    assert env[build_flags.MOCK_CATALOG_URL] == "http://127.0.0.1:4242/catalog"
    inference = json.loads(env[build_flags.MOCK_INFERENCE_ARGV])
    embedder = json.loads(env[build_flags.MOCK_EMBEDDER_ARGV])
    assert inference == ["/venv/bin/python", str(launch.REPO_ROOT / launch.MOCK_SERVER)]
    assert embedder == ["/venv/bin/python", str(launch.REPO_ROOT / launch.EMBEDDING_DOUBLE)]
    assert (launch.REPO_ROOT / launch.MOCK_SERVER).is_file()
    assert (launch.REPO_ROOT / launch.EMBEDDING_DOUBLE).is_file()
    # The MCP server double, for the suite to type into the form.
    assert json.loads(env["ERUDI_E2E_MCP_SERVER"]) == [
        "/venv/bin/python",
        str(launch.REPO_ROOT / launch.MCP_SERVER),
    ]
    assert (launch.REPO_ROOT / launch.MCP_SERVER).is_file()
    # The MLX seams belong to the macOS run (below).
    assert build_flags.MOCK_MLX_SERVER not in env
    assert build_flags.MOCK_MLX_EMBEDDER not in env
    assert env["ERUDI_E2E_ENGINE"] == "llama"
    assert "ERUDI_FORCE_CPU" not in env  # the launch's default, which a caller may set
    control = pathlib.Path(env["ERUDI_MOCK_CONTROL_DIR"])
    assert control == tmp_path / "mock-control"
    assert control.is_dir()
    # Every Hugging Face request goes to the mock the launcher started.
    assert env["HF_ENDPOINT"] == "http://127.0.0.1:4242"
    assert env["ERUDI_DISABLE_AUTOUPDATE"] == "1"


def test_the_macos_e2e_environment_runs_the_mlx_engine_on_the_mlx_seams(tmp_path):
    # Apple silicon runs the MLX engine, the one a Mac user gets: the MLX
    # seams run the checkout's mock (in its mlx and mlx-embeddings modes) in
    # the MLX child, the processor engine is not forced, and the suite is
    # told which engine it drives (the fixtures it installs follow it).
    from src.core import build_flags

    env = launch.e2e_environment(
        tmp_path, "http://127.0.0.1:4242", launch.REPO_ROOT, "/venv/bin/python", "darwin"
    )
    mock = str(launch.REPO_ROOT / launch.MOCK_SERVER)
    assert env[build_flags.MOCK_MLX_SERVER] == mock
    assert env[build_flags.MOCK_MLX_EMBEDDER] == mock
    assert build_flags.MOCK_INFERENCE_ARGV not in env
    assert build_flags.MOCK_EMBEDDER_ARGV not in env
    assert env[build_flags.MOCK_CATALOG_URL] == "http://127.0.0.1:4242/catalog"
    assert env[build_flags.MOCK_KEYRING] == str(tmp_path.resolve() / "mock-keyring.json")
    assert env["ERUDI_FORCE_CPU"] == ""
    assert env["ERUDI_E2E_ENGINE"] == "mlx"
    assert env["HF_ENDPOINT"] == "http://127.0.0.1:4242"
    assert env["ERUDI_DISABLE_AUTOUPDATE"] == "1"


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM is a hard kill on Windows")
def test_the_macos_e2e_launch_overrides_a_forced_processor_engine(tmp_path, monkeypatch, capsys):
    command, seen_file = _command(tmp_path)
    monkeypatch.setenv("ERUDI_FORCE_CPU", "1")
    code, result, _ = _run_main(
        tmp_path, monkeypatch, "sigterm", platform="darwin", extra=["--e2e"], command=command
    )
    assert code == 0, result
    app_env = json.loads((tmp_path / "root" / "app-env.json").read_text())
    for env in (app_env, json.loads(seen_file.read_text())):
        assert env["ERUDI_FORCE_CPU"] == ""
        assert env["ERUDI_E2E_ENGINE"] == "mlx"
        assert "ERUDI_MOCK_INFERENCE_ARGV" not in env
    assert "ERUDI_FORCE_CPU overridden" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("platform", "mode", "mock_keychain"),
    [
        pytest.param(
            "darwin",
            "sigterm",
            True,
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="SIGTERM is a hard kill on Windows"
            ),
        ),
        ("linux", "close", False),
    ],
)
def test_a_macos_launch_never_reads_the_login_keychain(
    tmp_path, monkeypatch, platform, mode, mock_keychain
):
    # Chromium reads its cookie key from the login keychain: an item another
    # Erudi created makes macOS ask, and until the prompt is answered the
    # window sends no request and the app ignores SIGTERM. The mock keychain
    # keeps every launch of this script away from it.
    code, result, _ = _run_main(tmp_path, monkeypatch, mode, platform=platform)
    assert code == 0, result
    argv = json.loads((tmp_path / "root" / "app-argv.json").read_text())
    assert ("--use-mock-keychain" in argv) is mock_keychain


def test_the_e2e_flag_puts_the_environment_on_the_app_and_the_suite(tmp_path, monkeypatch):
    command, seen_file = _command(tmp_path)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    code, result, _ = _run_main(tmp_path, monkeypatch, "close", extra=["--e2e"], command=command)
    assert code == 0, result
    app_env = json.loads((tmp_path / "root" / "app-env.json").read_text())
    seen = json.loads(seen_file.read_text())
    for env in (app_env, seen):
        assert json.loads(env["ERUDI_MOCK_INFERENCE_ARGV"])[0] == sys.executable
        assert env["ERUDI_MOCK_CONTROL_DIR"] == str((tmp_path / "root" / "mock-control").resolve())
        assert env["HF_ENDPOINT"] == result["hf_endpoint"]
        assert env["ERUDI_DISABLE_AUTOUPDATE"] == "1"
    # The Hugging Face mock the app was pointed at answered the suite while the
    # app was up, wrote its journal in the control directory, and is gone.
    assert seen["hf_answer"] == {"standardEnvVars": [], "harnesses": {}}
    journal = (tmp_path / "root" / "mock-control").glob("journal-hf-*.ndjson")
    records = [json.loads(line) for path in journal for line in path.read_text().splitlines()]
    assert records[0]["event"] == "start"
    with pytest.raises(OSError):
        urllib.request.urlopen(result["hf_endpoint"] + "/api/agent-harnesses", timeout=2)


def test_the_e2e_values_override_the_callers_and_say_so(tmp_path, monkeypatch, capsys):
    # The run must be what the suite assumes (offline, mocked, no updater): a
    # value from the caller's environment is replaced, and the log names the
    # variable, never its value (it may carry a token).
    command, seen_file = _command(tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:5555/secret-ish")
    monkeypatch.setenv("ERUDI_MOCK_INFERENCE_ARGV", '["/elsewhere/python", "x.py"]')
    monkeypatch.setenv("ERUDI_DISABLE_AUTOUPDATE", "1")  # same value: nothing to say
    code, result, _ = _run_main(tmp_path, monkeypatch, "close", extra=["--e2e"], command=command)
    assert code == 0, result
    seen = json.loads(seen_file.read_text())
    assert seen["HF_ENDPOINT"] == result["hf_endpoint"] != "http://127.0.0.1:5555/secret-ish"
    assert json.loads(seen["ERUDI_MOCK_INFERENCE_ARGV"])[0] == sys.executable
    out = capsys.readouterr().out
    assert "HF_ENDPOINT overridden" in out
    assert "ERUDI_MOCK_INFERENCE_ARGV overridden" in out
    assert "ERUDI_DISABLE_AUTOUPDATE overridden" not in out
    assert "secret-ish" not in out and "/elsewhere/python" not in out


def test_the_e2e_flag_refuses_a_data_root_that_is_not_empty(tmp_path, monkeypatch):
    # Every spec group assumes a first launch on its own data root.
    root = tmp_path / "root"
    root.mkdir()
    (root / "left-over.txt").write_text("from an earlier run")
    command, seen_file = _command(tmp_path)
    code, result, summary = _run_main(
        tmp_path, monkeypatch, "close", extra=["--e2e"], command=command
    )
    assert code == 1
    assert result["launched"] is False
    assert any("not empty" in e for e in result["errors"]), result["errors"]
    assert not (root / "app-env.json").exists()  # the app never started
    assert not seen_file.exists()
    assert "not empty" in summary.read_text(encoding="utf-8")


def test_without_the_e2e_flag_no_seam_is_armed(tmp_path, monkeypatch):
    for name in ("ERUDI_MOCK_INFERENCE_ARGV", "ERUDI_MOCK_EMBEDDER_ARGV", "ERUDI_MOCK_CONTROL_DIR"):
        monkeypatch.delenv(name, raising=False)
    code, result, _ = _run_main(tmp_path, monkeypatch, "close")
    assert code == 0, result
    app_env = json.loads((tmp_path / "root" / "app-env.json").read_text())
    assert not any(name.startswith("ERUDI_MOCK_") for name in app_env)


def test_summary_title_and_suite_line():
    result = {
        "os": "Windows",
        "launched": True,
        "command": ["node", "cli.js", "test"],
        "command_exit": 0,
        "command_seconds": 21.4,
    }
    text = launch.render_summary(result, title="End-to-end: fresh-install")
    assert text.startswith("### End-to-end: fresh-install (Windows, advisory)")
    assert "Suite: passed in 21.4 s" in text
    assert launch.render_launch_summary(result, "T") + launch.render_close_summary(result) == (
        launch.render_summary(result, "T")
    )


def test_a_hugging_face_mock_that_does_not_start_stops_the_launch(tmp_path, monkeypatch):
    # No app without the mock: it would reach for the real Hub.
    monkeypatch.setattr(launch, "HF_MOCK", pathlib.Path("tools/inference-mock/no-such-mock.py"))
    monkeypatch.setattr(launch, "HF_MOCK_START_SECONDS", 5)
    command, seen_file = _command(tmp_path)
    code, result, _ = _run_main(tmp_path, monkeypatch, "close", extra=["--e2e"], command=command)
    assert code == 1
    assert result["launched"] is False
    assert any("Hugging Face mock" in e for e in result["errors"]), result["errors"]
    assert not (tmp_path / "root" / "app-env.json").exists()
    assert not seen_file.exists()


def test_the_hugging_face_mock_is_the_checkouts():
    assert (launch.REPO_ROOT / launch.HF_MOCK).is_file()


# ── A second launch on the same data root (--relaunch) ───────────────────────


def test_a_relaunch_reuses_the_data_root_and_answers_for_its_own_launch(tmp_path, monkeypatch):
    # The first launch leaves its DevTools port file, its ready and stop lines
    # in the app log, and the Hugging Face mock's port file behind. The second
    # launch must wait for its own app (published late here) and its own mock,
    # never take the first launch's ports for the new ones.
    command, seen_file = _command(tmp_path)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    code, first, _ = _run_main(tmp_path, monkeypatch, "close", extra=["--e2e"], command=command)
    assert code == 0, first
    root = tmp_path / "root"
    marker = root / "data" / "kept.txt"
    marker.parent.mkdir(parents=True)
    marker.write_text("from the first launch")

    code, second, _ = _run_main(
        tmp_path,
        monkeypatch,
        "close",
        extra=["--e2e", "--relaunch", "--cdp-timeout", "30", "--health-timeout", "30"],
        command=command,
        FAKE_PUBLISH_DELAY="2",
    )
    assert code == 0, second
    assert marker.read_text() == "from the first launch"  # nothing was wiped
    assert second["cdp_seconds"] >= 2 and second["health_seconds"] >= 2
    seen = json.loads(seen_file.read_text())
    assert seen["ERUDI_E2E_CDP_PORT"] == str(second["cdp_port"])
    assert seen["ERUDI_E2E_BACKEND_PORT"] == str(second["health_port"])
    # The suite of the second launch talks to the second Hugging Face mock.
    assert seen["HF_ENDPOINT"] == second["hf_endpoint"]
    assert seen["hf_answer"] == {"standardEnvVars": [], "harnesses": {}}
    assert second["shutdown_clean"] and second["backend_stop_logged"]
    # Each launch keeps its own output.
    assert (root / "launch-output.log").is_file()
    assert (root / "launch-output-2.log").is_file()


def test_a_rotated_app_log_is_read_from_its_start(tmp_path):
    # main.js rotates the app log: a log now shorter than the launch's start
    # offset was rotated during the launch, and all of it is this launch's.
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "erudi-backend.log").write_text(
        "[t] Backend reported ready on port 27190; confirming health...\n"
        "[t] Stopping backend process before quit\n"
    )
    start = 10_000
    assert launch.read_backend_port(tmp_path, start) == 27190
    assert launch.STOP_MARKER in launch.read_app_log(tmp_path, start)


def test_a_devtools_port_file_that_cannot_be_removed_fails_the_launch_cleanly(
    tmp_path, monkeypatch
):
    # A file the OS refuses to remove (a handle still open on Windows) fails
    # the launch with a result, never an exception out of the suite.
    stale = tmp_path / "root" / "electron" / "DevToolsActivePort"
    stale.mkdir(parents=True)  # unlink() refuses a directory on every OS
    code, result, _ = _run_main(tmp_path, monkeypatch, "close")
    assert code == 1
    assert result["launched"] is False
    assert any("DevToolsActivePort" in e for e in result["errors"]), result["errors"]


def test_a_relaunch_needs_its_own_graceful_stop_line(tmp_path, monkeypatch):
    # The first launch's `Stopping backend process before quit` does not count
    # for the second one.
    code, first, _ = _run_main(tmp_path, monkeypatch, "close", extra=["--e2e"])
    assert code == 0, first
    code, second, _ = _run_main(
        tmp_path, monkeypatch, "close", extra=["--e2e", "--relaunch"], FAKE_SILENT="1"
    )
    assert code == 1
    assert second["backend_stop_logged"] is False
    assert any("Stopping backend process" in e for e in second["errors"]), second["errors"]


def test_a_relaunch_refuses_a_data_root_with_no_earlier_launch(tmp_path, monkeypatch):
    command, seen_file = _command(tmp_path)
    code, result, _ = _run_main(
        tmp_path, monkeypatch, "close", extra=["--e2e", "--relaunch"], command=command
    )
    assert code == 1
    assert result["launched"] is False
    assert any("no earlier launch" in e for e in result["errors"]), result["errors"]
    assert not seen_file.exists()


def test_a_relaunch_is_an_end_to_end_launch(tmp_path):
    with pytest.raises(SystemExit):
        launch.main([sys.executable, "--data-root", str(tmp_path), "--relaunch"])


def test_the_backend_gone_check_follows_the_port_the_app_named_last(tmp_path, monkeypatch):
    # A backend restarted during the suite (the inference engine switch) may
    # come back on another port: the close checks the one the app named last,
    # among the lines of this launch only.
    logs = tmp_path / "logs"
    logs.mkdir()
    app_log = logs / "erudi-backend.log"
    app_log.write_text("[t] Backend reported ready on port 27100; confirming health...\n")
    start = app_log.stat().st_size
    with open(app_log, "a") as handle:
        handle.write("[t] Backend reported ready on port 27101; confirming health...\n")
        handle.write("[t] Renderer requested a backend restart.\n")
        handle.write("[t] Backend reported ready on port 27102; confirming health...\n")
        handle.write("[t] Stopping backend process before quit\n")
    polled = []

    def fake_answers(url, timeout):
        polled.append(url)
        return False

    monkeypatch.setattr(launch, "backend_answers", fake_answers)
    monkeypatch.setattr(launch, "PLATFORM", "linux")
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    result = {"health_port": 27101, "cdp_port": None, "errors": [], "app_log_start": start}
    args = type("Args", (), {"grace": 1})()
    launch._check_shutdown(proc, tmp_path, args, result)
    assert polled and all(":27102/" in url for url in polled), polled
    assert result["backend_stop_logged"] is True


def test_the_session_token_is_read_in_the_app_window(tmp_path, monkeypatch):
    # The backend refuses every request without it (#89); the packaged app
    # mints it and takes none from outside, so the launcher reads it where
    # the window's own code does: the preload bridge.
    monkeypatch.setenv("FAKE_SESSION_TOKEN", "w" * 43)
    proc, root = _fake_app(tmp_path, "close")
    try:
        assert launch.read_session_token(_published_port(root)) == "w" * 43
    finally:
        _reap(proc)


def test_the_health_check_carries_the_token_and_nothing_records_it(tmp_path, monkeypatch):
    token = "k" * 43
    code, result, summary = _run_main(tmp_path, monkeypatch, "close", FAKE_SESSION_TOKEN=token)
    assert code == 0, result
    assert result["health_seconds"] is not None
    assert token not in json.dumps(result)
    assert token not in summary.read_text(encoding="utf-8")


def test_poll_http_sends_the_headers_it_is_given():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("X-Erudi-Session"))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a):
            pass

    httpd = LoopbackHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/x"
        assert launch.poll_http(url, 5, headers={"X-Erudi-Session": "t" * 43}).ok
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert seen == ["t" * 43]


def test_a_backend_that_refuses_the_probe_still_answers():
    # The close probes without the token: a 401 is a backend still running.
    with _Server({"/erudi/health/": (401, b"{}", {})}) as srv:
        assert launch.backend_answers(f"http://127.0.0.1:{srv.port}/erudi/health/", 2) is True
    assert launch.backend_answers("http://127.0.0.1:1/erudi/health/", 1) is False
