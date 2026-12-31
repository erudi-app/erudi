"""Start the MCP double (``tools/inference-mock/mcp_server.py``) from a test."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "inference-mock" / "mcp_server.py"


def local_argv(*options: str) -> list[str]:
    return [sys.executable, str(SCRIPT), *options]


def load():
    spec = importlib.util.spec_from_file_location("erudi_mcp_double", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def online(*options: str):
    """The double on a free loopback port, in this process: its ``url``."""
    double = load()
    parser_argv = ["--http", "0", *options]
    started: list = []
    real = double.http_server

    def keep(server, port):
        httpd = real(server, port)
        started.append(httpd)
        return httpd

    double.http_server = keep
    thread = threading.Thread(target=double.main, args=(parser_argv,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not started and time.monotonic() < deadline:
        time.sleep(0.01)
    httpd = started[0]
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(5)


def journal(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]  # not one half written


def alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
