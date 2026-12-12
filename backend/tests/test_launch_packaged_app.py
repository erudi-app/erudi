"""scripts/ci/launch_packaged_app.py: launch, poll and close the packaged app.

The script runs on the hosted runners (app-build-smoke.yml); what can be proved
without a runner is proved here: the polling and timeout logic against a local
fake HTTP server, and the shutdown ladder against dummy child processes.
"""

import http.server
import importlib.util
import json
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


def test_find_health_scans_the_backend_port_window():
    with _Server({"/erudi/health/": (200, b"{}", {})}) as srv:
        result = launch.find_health([1, srv.port], timeout=5, interval=0.1)
    assert result.ok
    assert result.port == srv.port


def test_find_health_fails_when_no_port_answers():
    result = launch.find_health([1, 2], timeout=1, interval=0.1)
    assert not result.ok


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
    result = launch.stop_app(proc, stages, grace=3)
    assert result.graceful
    assert result.stage == "stdin-quit"
    assert proc.poll() is not None


def test_stop_app_never_escalates_when_the_first_stage_works():
    proc = _spawn(_STDIN_QUIT)
    called = []
    stages = [("first", _write_quit), ("second", lambda p: called.append("second"))]
    result = launch.stop_app(proc, stages, grace=3)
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

    result = launch.stop_app(proc, [("broken", boom), ("stdin-quit", _write_quit)], grace=3)
    assert result.graceful
    assert result.stage == "stdin-quit"
    assert any("broken" in e for e in result.errors)


def test_stop_app_on_an_already_exited_app():
    proc = _spawn("pass")
    proc.wait(timeout=10)
    result = launch.stop_app(proc, [("noop", lambda p: None)], grace=1)
    assert result.graceful
    assert result.stage == "already-exited"


def test_shutdown_stages_are_ordered_per_platform():
    names = lambda platform: [n for n, _ in launch.shutdown_stages(platform, 9222)]  # noqa: E731
    assert names("win32") == ["cdp-close-pages", "taskkill"]
    assert names("darwin") == ["cdp-close-pages", "osascript-quit", "sigterm"]
    assert names("linux") == ["cdp-close-pages", "sigterm"]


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
            "leftover_postmasters": [],
            "errors": [],
        }
    )
    assert "Launched: yes" in text
    assert "/json/version: 4.2 s" in text
    assert "Backend health: 31.0 s" in text
    assert "Clean shutdown: yes" in text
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


_FAKE_APP = """
import http.server, sys, threading
port = int([a for a in sys.argv if a.startswith('--remote-debugging-port=')][0].split('=')[1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = b'{"Browser": "Fake"}'
        self.send_response(200)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def log_message(self, *a):
        pass
s = http.server.HTTPServer(('127.0.0.1', port), H)
threading.Thread(target=s.serve_forever, daemon=True).start()
sys.stdin.readline()
"""


def test_run_end_to_end_against_a_fake_app(tmp_path):
    """A stand-in app answers /json/version and the health route on one port and
    quits on a line of stdin: main() runs from launch to a clean shutdown (the
    health route is gone after the exit, as the real backend's must be)."""
    app = tmp_path / "fake_app.py"
    app.write_text(_FAKE_APP)
    port = launch.free_port()
    summary = tmp_path / "summary.md"
    result_file = tmp_path / "result.json"
    code = launch.main(
        [
            sys.executable,
            "--arg",
            str(app),
            "--cdp-port",
            str(port),
            "--health-ports",
            str(port),
            "--data-root",
            str(tmp_path / "root"),
            "--summary-file",
            str(summary),
            "--result-file",
            str(result_file),
            "--cdp-timeout",
            "20",
            "--health-timeout",
            "20",
            "--grace",
            "5",
            "--stdin-quit",
        ]
    )
    result = json.loads(result_file.read_text(encoding="utf-8"))
    assert code == 0, result
    assert result["launched"] and result["shutdown_clean"]
    assert (tmp_path / "root").is_dir()
    assert "Clean shutdown: yes" in summary.read_text(encoding="utf-8")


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
    assert "if" not in step  # every leg: macOS, Windows, Linux
    here = names.index(step["name"])
    assert here < names.index("Update over v1.1.2")
    assert names.index("Build packaged app (unsigned, no publish)") < here


def test_workflow_uploads_the_launch_logs_on_failure_for_seven_days():
    steps = _smoke_steps()
    step = _launch_step(steps)
    (upload,) = [s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    assert upload["with"]["retention-days"] == 7
    assert step["id"] in upload["if"]
    assert "failure" in upload["if"]
