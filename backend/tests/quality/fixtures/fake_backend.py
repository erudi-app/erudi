"""A stand-in for `backend/run.py`, for the quality session's unit tests.

It speaks the launcher's contract the session reads (log lines mixed with the
newline-delimited JSON events `starting`, `ready`, `shutdown`, `startup_error`
on stdout; a clean exit when its stdin closes) and serves the few API routes
the session calls, from a JSON file under `ERUDI_DATA_ROOT`, so a restart on
the same root finds its rows again. At boot it deletes every folder of
`<root>/data/models` that is not the id of a ready row, as the real backend
does (`_cleanup_orphaned_models`): weights provisioned there would vanish.

`FAKE_BACKEND_MODE` picks the behaviour:
  serve          (default) boot, serve, stop cleanly on stdin EOF
  startup_error  emit a `startup_error` event and exit 1
  exit_early     exit 3 before any event
  ignore_stdin   boot and serve, never stop on stdin EOF
  orphan         boot, start a detached process that names the data root in
                 its argv (as a postgres or an inference child would), then
                 stop on stdin EOF without stopping it
  leak_child     boot, start a detached child whose command line does not
                 name the root (as the MLX inference child), then stop on
                 stdin EOF without stopping it
  orphan_at_exit boot; on stdin EOF start a detached process naming the
                 root, then exit (a postmaster pg_ctl left behind)
  die            boot, then exit 4 on its own after three seconds (after the start returned)
  exit_after_ready  boot, then exit 0 at once
  no_catalog_refresh  serve, as a release from before that setting: it is not
                 among the settings, and a PUT of it alone is a 422
  dir_in_use_once   the first start emits `startup_error` DATA_DIR_IN_USE, as a
                 backend whose predecessor still holds the folder; then serve
"""

import json
import os
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODE = os.environ.get("FAKE_BACKEND_MODE", "serve")
ROOT = Path(os.environ["ERUDI_DATA_ROOT"])
DATA = ROOT / "data"
DB = DATA / "fake-db.json"
SETTINGS = DATA / "fake-settings.json"
CATALOG = [
    {"id": 1, "name": "Some model", "local": 0, "link": "org/Some-GGUF"},
    {"id": 2, "name": "Qwen3 0.6B", "local": 0, "link": "Qwen/Qwen3-0.6B-GGUF"},
    {"id": 3, "name": "Other model", "local": 0, "link": "org/Other-GGUF"},
]
WATCHED_ENV = (
    "ERUDI_CTX",
    "ERUDI_KB_AGENTIC",
    "HTTPS_PROXY",
    "ERUDI_WATCH_STDIN",
    "ERUDI_NO_PARENT_WATCHDOG",
    "HF_TOKEN",
)


class _Server(ThreadingHTTPServer):
    def server_bind(self):
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def emit(event):
    print(json.dumps(event), flush=True)


def load_rows():
    if DB.exists():
        return json.loads(DB.read_text(encoding="utf-8"))
    return [dict(row, is_attached_to_kb=False) for row in CATALOG]


def save_rows(rows):
    DATA.mkdir(parents=True, exist_ok=True)
    DB.write_text(json.dumps(rows), encoding="utf-8")


def boot():
    rows = load_rows()
    save_rows(rows)
    ready_ids = {str(row["id"]) for row in rows if row["local"] == 1}
    models = DATA / "models"
    if models.is_dir():
        for child in models.iterdir():
            if child.name not in ready_ids:
                shutil.rmtree(child, ignore_errors=True)
    boots = ROOT / "fake-boots.json"
    seen = json.loads(boots.read_text(encoding="utf-8")) if boots.exists() else []
    seen.append({name: os.environ.get(name) for name in WATCHED_ENV})
    boots.write_text(json.dumps(seen), encoding="utf-8")


class Api(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep stdout for the launcher events
        pass

    def _send(self, status, body=None):
        if body == "null":
            data = b"null"
        else:
            data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        rows = load_rows()
        if self.path == "/erudi/llms/":
            return self._send(200, rows)
        if self.path == "/erudi/health/":
            return self._send(200, {"status": "ok", "db": "ok"})
        if self.path == "/erudi/user_settings/":
            settings = {"language": "en"}
            if MODE != "no_catalog_refresh":
                settings["catalog_refresh_enabled"] = True
            if SETTINGS.exists():
                settings.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
            return self._send(200, settings)
        if self.path == "/erudi/llms/loaded":
            return self._send(200, "null")
        if self.path.startswith("/erudi/llms/generation/status"):
            return self._send(200, {"busy": False, "holder": None, "waiting": 0})
        if self.path.startswith("/erudi/llms/"):
            wanted = self.path.rsplit("/", 1)[-1]
            for row in rows:
                if str(row["id"]) == wanted:
                    return self._send(200, row)
            return self._send(404, {"detail": "not found"})
        return self._send(404, {"detail": "not found"})

    def do_PUT(self):
        rows = load_rows()
        wanted = self.path.rsplit("/", 1)[-1]
        body = self._body()
        if self.path == "/erudi/user_settings/":
            if MODE == "no_catalog_refresh":
                return self._send(422, {"detail": "At least one setting must be provided"})
            SETTINGS.write_text(json.dumps(body), encoding="utf-8")
            return self._send(200, {"language": "en", **body})
        for row in rows:
            if str(row["id"]) == wanted:
                row.update({k: body[k] for k in ("name", "local", "link")})
                save_rows(rows)
                return self._send(200, row)
        return self._send(404, {"detail": "not found"})

    def do_POST(self):
        if self.path == "/erudi/llms/loaded/unload":
            self._body()
            self.send_response(204)
            self.end_headers()
            return None
        return self._send(404, {"detail": "not found"})


def wait_for_stdin_eof():
    while sys.stdin.buffer.read(1024):
        pass


def start_orphan(marker=None):
    marker = marker or str(ROOT / "orphan-marker")
    argv = [sys.executable, "-c", "import time; time.sleep(600)", marker]
    kwargs = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(argv, **kwargs)


def main():
    print("INFO fake backend log line, not an event", flush=True)
    if MODE == "startup_error":
        emit({"event": "startup_error", "code": "DATA_PREP_ERROR", "message": "cannot prepare"})
        sys.exit(1)
    if MODE == "exit_early":
        sys.exit(3)
    held = ROOT / "fake-dir-in-use-seen"
    if MODE == "dir_in_use_once" and not held.exists():
        held.write_text("", encoding="utf-8")
        emit({"event": "startup_error", "code": "DATA_DIR_IN_USE", "message": "held"})
        sys.exit(1)
    boot()
    server = _Server(("127.0.0.1", 0), Api)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    emit({"event": "starting", "port": port, "data_path": str(DATA), "first_run": False})
    print("{not json either", flush=True)
    if MODE == "exit_after_ready":  # `ready`, for a port no longer served
        server.shutdown()
        server.server_close()
    emit({"event": "ready", "port": port})
    if MODE == "orphan":
        start_orphan()
    if MODE == "leak_child":
        # A checksum of the root, never the root itself: the command line does not name it.
        start_orphan(f"leaked-child-{zlib.crc32(str(ROOT).encode())}")
    if MODE == "exit_after_ready":
        sys.exit(0)
    if MODE == "die":
        time.sleep(3)
        sys.exit(4)
    if MODE == "ignore_stdin":
        while True:
            time.sleep(1)
    wait_for_stdin_eof()
    if MODE == "orphan_at_exit":
        time.sleep(1.1)  # a later second than the backend's start: the floor tells them apart
        start_orphan(str(ROOT / "orphan-at-exit"))
    server.shutdown()
    emit({"event": "shutdown"})


if __name__ == "__main__":
    main()
