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

import pytest
import yaml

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

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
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
    assert seen == [["taskkill", "/PID", "4242", "/T"]]  # no /F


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

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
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
    assert "Backend health: 31.0 s" in text
    assert "Clean shutdown: yes" in text
    assert "Graceful backend stop logged: yes" in text
    failed = launch.render_summary({"os": "Linux", "launched": False, "errors": ["boom"]})
    assert "Launched: no" in failed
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
_FAKE_APP = """
import http.server, json, os, pathlib, signal, sys, threading
root = pathlib.Path(os.environ["ERUDI_DATA_ROOT"])
mode = os.environ["FAKE_MODE"]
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
class Cdp(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/json/version":
            reply(self, {"Browser": "Chrome/1", "User-Agent": "Mozilla/5.0 Electron/30.0"})
        elif self.path == "/json/list":
            reply(self, [{"id": "P1", "type": "page"}])
        elif self.path == "/json/close/P1":
            reply(self, "closing")
            if mode == "close":
                quit_event.set()
    def log_message(self, *a):
        pass
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        reply(self, {"status": "ok", "db": os.environ.get("FAKE_DB", "ok")})
    def log_message(self, *a):
        pass
assert "--remote-debugging-port=0" in sys.argv
# Signal handlers first: the port files are the readiness signal, and a test
# may signal the app the moment it sees them.
if mode == "sigterm":
    signal.signal(signal.SIGTERM, lambda *a: quit_event.set())
if mode == "deaf" and hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
cdp = http.server.HTTPServer(("127.0.0.1", 0), Cdp)
health = http.server.HTTPServer(("127.0.0.1", 0), Health)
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


def _run_main(tmp_path, monkeypatch, mode, platform="linux", grace="60", health_poll="60", **env):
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
    assert "Clean shutdown: yes" in summary.read_text(encoding="utf-8")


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


def _launch_step(steps):
    (step,) = [s for s in steps if "launch_packaged_app.py" in str(s.get("run", ""))]
    return step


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


def test_workflow_uploads_the_launch_logs_on_failure_for_seven_days_without_gating():
    steps = _smoke_steps()
    step = _launch_step(steps)
    (upload,) = [s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert upload["with"]["retention-days"] == 7
    assert upload["continue-on-error"] is True
    assert step["id"] in upload["if"]
    assert "failure" in upload["if"]


def test_workflow_linux_prepares_xvfb_and_checks_the_executable():
    run = _launch_step(_smoke_steps())["run"]
    assert "apt-get update" in run
    assert 'test -x "$APP"' in run
