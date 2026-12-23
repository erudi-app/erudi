"""Every HTTP server the repository starts skips the reverse DNS lookup.

``http.server.HTTPServer.server_bind`` names the server with
``socket.getfqdn(host)``, a PTR query that takes about 30 s on GitHub's
hosted macOS runners (actions/runner-images#8649): a fake app, a mock or a
fixture server built on the stock class starts 30 s late there, and a test
waiting for it times out. Nothing reads the name, so every server overrides
``server_bind`` with the plain socket bind (``tests._helpers._NoReverseLookup``
in the test suite, the same three lines in the standalone scripts and mocks).
"""

from __future__ import annotations

import re
import socket
from pathlib import Path

import pytest

from tests._helpers import LoopbackHTTPServer, LoopbackThreadingHTTPServer

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNED = ("backend/src", "backend/tests", "backend/run.py", "scripts", "tools")
# A stock server built directly: ``HTTPServer((...``, ``ThreadingHTTPServer((...``.
_STOCK_BUILT = re.compile(r"(?<![\w])(?:http\.server\.)?(?:Threading)?HTTPServer\(\(")
# A class over a stock server: its indent is group 1, its bases group 2.
_SUBCLASS = re.compile(r"^( *)class \w+\(([^)]*HTTPServer\b[^)]*)\):", re.M)
_PLAIN_BIND = "socketserver.TCPServer.server_bind(self)"


def _sources():
    for entry in SCANNED:
        path = REPO_ROOT / entry
        files = [path] if path.is_file() else sorted(path.rglob("*.py"))
        for file in files:
            if "venv" in file.parts or "node_modules" in file.parts or file == Path(__file__):
                continue
            yield file, file.read_text(encoding="utf-8")


def _class_body(text: str, match: re.Match) -> str:
    indent = len(match.group(1))
    body = []
    for line in text[match.end() :].split("\n")[1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
    return "\n".join(body)


def test_no_server_is_built_on_the_stock_bind():
    built = [
        f"{file.relative_to(REPO_ROOT).as_posix()}:{text[: match.start()].count(chr(10)) + 1}"
        for file, text in _sources()
        for match in _STOCK_BUILT.finditer(text)
    ]
    assert built == []


def test_every_server_class_binds_without_the_lookup():
    seen, unbound = [], []
    for file, text in _sources():
        for match in _SUBCLASS.finditer(text):
            where = f"{file.relative_to(REPO_ROOT).as_posix()}:{text[: match.start()].count(chr(10)) + 1}"
            seen.append(where)
            if "_NoReverseLookup" in match.group(2):
                continue
            if _PLAIN_BIND not in _class_body(text, match):
                unbound.append(where)
    # The scan reaches the servers it exists for: the mocks the end-to-end
    # suite and the quality engine start.
    assert any("tools/inference-mock/mock_server.py" in where for where in seen)
    assert any("tools/inference-mock/hf_mock_server.py" in where for where in seen)
    assert unbound == []


@pytest.mark.parametrize("server", [LoopbackHTTPServer, LoopbackThreadingHTTPServer])
def test_the_loopback_servers_never_ask_for_their_name(server, monkeypatch):
    def lookup(*args):
        raise AssertionError("reverse DNS lookup")

    monkeypatch.setattr(socket, "getfqdn", lookup)
    httpd = server(("127.0.0.1", 0), object)
    try:
        assert httpd.server_port == httpd.socket.getsockname()[1] != 0
        assert httpd.server_name == "127.0.0.1"
    finally:
        httpd.server_close()
