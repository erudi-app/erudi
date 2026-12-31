#!/usr/bin/env python3
"""An MCP server for the tests: a double of the servers a user connects.

    python mcp_server.py [options]                 on its input and output (a local server)
    python mcp_server.py --http PORT [options]     on http://127.0.0.1:PORT/mcp (an online one)

Standard library only: the end-to-end suite starts it with the runner's Python. Its tools:

    get_item      {"id": str}    declared read-only; answers "item <id>"
    create_item   {"name": str}  declared not destructive
    delete_item   {"id": str}    declared destructive
    undeclared    {}             declares nothing
    environment   {}             read-only; the names of its environment variables
    picture       {}             read-only; a line of text and a 1x1 PNG
    long          {"n": int}     read-only; n characters
    fail          {}             read-only; an error result
    slow          {"s": number}  read-only; answers after s seconds
    crash         {}             read-only; the process ends at once (HTTP: answers 500)

HTTP, a call of ``nonsense``, which is not listed, is answered by JSON that is no message.

Options:

    --name NAME           the server's name and the first word of its instructions
    --only A,B            the tools it lists
    --extra N             N more read-only tools, extra_1 to extra_N
    --describe TEXT       the description of get_item
    --state FILE          a JSON object of the options `only`, `extra` and `describe`, read at
                          every listing: a test changes the server while it runs
    --calls FILE          a line of JSON per call it received, {"tool", "arguments"}, and
                          {"cancelled": id} per call it is told to give up
    --announce-changes    says that its tools changed, without a pause (a local server)
    --banner              writes a line that is no message on its output first
    --ignore-eof          stays when its input closes and ignores SIGTERM
    --child               starts a process of its own, whose pid goes to --calls first
    --detach              that process leads a session of its own
    --refuse TEXT         writes TEXT on its standard error and exits 1
    --key KEY             HTTP: 401 without "Authorization: Bearer KEY"
    --oauth               HTTP: 401 without a token it gave; it is also the authorization
                          server (discovery, registration, PKCE, refresh), which says yes at once
                          POST /revoke makes it forget the access tokens, and with
                          ?refresh=503 answer that to the next refreshes
    --token-seconds N     HTTP: the life of an access token (3600)
    --forget-sessions     HTTP: the first call of each session is answered 404, once
    --silent-list         the list of the tools is never answered
    --silent-delete       HTTP: a session's DELETE is never answered
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5E"
    "rkJggg=="
)


def _schema(**properties: str) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in properties.items()},
        "required": list(properties),
    }


def _tool(name: str, description: str, schema: dict, annotations: dict | None) -> dict:
    tool = {"name": name, "description": description, "inputSchema": schema}
    return {**tool, "annotations": annotations} if annotations is not None else tool


READS = {"readOnlyHint": True}
TOOLS = [
    _tool("get_item", "Read an item.", _schema(id="string"), READS),
    _tool(
        "create_item",
        "Create an item.",
        _schema(name="string"),
        {"readOnlyHint": False, "destructiveHint": False},
    ),
    _tool(
        "delete_item",
        "Delete an item.",
        _schema(id="string"),
        {"readOnlyHint": False, "destructiveHint": True},
    ),
    _tool("undeclared", "Does something.", _schema(), None),
    _tool("environment", "List the environment.", _schema(), READS),
    _tool("picture", "Show a picture.", _schema(), READS),
    _tool("long", "Write a long text.", _schema(n="integer"), READS),
    _tool("fail", "Always fails.", _schema(), READS),
    _tool("slow", "Answers late.", _schema(s="number"), READS),
    _tool("crash", "Ends the server.", _schema(), READS),
]


_journal = threading.Lock()


class Server:
    def __init__(self, options: argparse.Namespace):
        self.options = options

    def _setting(self, name: str):
        if self.options.state:
            try:
                with open(self.options.state, encoding="utf-8") as file:
                    state = json.load(file)
            except FileNotFoundError:
                state = {}
            if name in state:
                return state[name]
        return getattr(self.options, name)

    def tools(self) -> list[dict]:
        only = self._setting("only")
        listed = [t for t in TOOLS if not only or t["name"] in only.split(",")]
        describe = self._setting("describe")
        if describe:
            listed = [
                {**t, "description": describe} if t["name"] == "get_item" else t for t in listed
            ]
        extra = [
            _tool(f"extra_{i}", "One more tool.", _schema(id="string"), READS)
            for i in range(1, int(self._setting("extra")) + 1)
        ]
        return listed + extra

    def journal(self, entry: dict) -> None:
        if self.options.calls:
            # One thread at a time: two appends at once overwrite each other on Windows.
            with _journal, open(self.options.calls, "a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")

    def call(self, name: str, arguments: dict) -> dict:
        self.journal({"tool": name, "arguments": arguments})
        if name == "crash":
            os._exit(3)
        if name == "fail":
            return {"content": [{"type": "text", "text": "it failed"}], "isError": True}
        if name == "slow":
            time.sleep(float(arguments["s"]))
        text = {
            "get_item": lambda: f"item {arguments['id']}",
            "create_item": lambda: f"created {arguments['name']}",
            "delete_item": lambda: f"deleted {arguments['id']}",
            "environment": lambda: ",".join(sorted(os.environ)),
            "long": lambda: "x" * int(arguments["n"]),
        }.get(name, lambda: "done")()
        content = [{"type": "text", "text": text}]
        if name == "picture":
            content.append({"type": "image", "data": PNG, "mimeType": "image/png"})
        return {"content": content}

    def answer(self, message: dict) -> dict | None:
        """The response to a JSON-RPC message, None for a notification."""
        method, identifier = message.get("method"), message.get("id")
        if identifier is None:
            if method == "notifications/cancelled":
                self.journal({"cancelled": message["params"]["requestId"]})
            return None
        params = message.get("params") or {}
        if method == "initialize":
            result = {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": self.options.name, "version": "1"},
                "instructions": f"{self.options.name}: read an item before you change it.",
            }
        elif method == "tools/list":
            if self.options.silent_list:
                time.sleep(20)
            result = {"tools": self.tools()}
        elif method == "tools/call":
            result = self.call(params["name"], params.get("arguments") or {})
        elif method == "ping":
            result = {}
        else:
            error = {"code": -32601, "message": "Method not found"}
            return {"jsonrpc": "2.0", "id": identifier, "error": error}
        return {"jsonrpc": "2.0", "id": identifier, "result": result}


def serve_stdio(server: Server) -> None:
    options = server.options
    if options.refuse:
        print(options.refuse, file=sys.stderr, flush=True)
        sys.exit(1)
    if options.ignore_eof and hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if options.child:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=options.detach
        )
        server.journal({"child": child.pid})
    if options.banner:
        print("Welcome to the server", flush=True)
    writing = threading.Lock()

    def announce() -> None:
        change = json.dumps({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        while True:
            with writing:
                print(change, flush=True)
            time.sleep(0.002)

    if options.announce_changes:
        threading.Thread(target=announce, daemon=True).start()

    def handle(message: dict) -> None:
        response = server.answer(message)
        if response is not None:
            with writing:
                print(json.dumps(response), flush=True)

    # UTF-8 whatever the system's: the protocol's encoding.
    for line in open(sys.stdin.fileno(), encoding="utf-8", closefd=False):
        threading.Thread(target=handle, args=(json.loads(line),), daemon=True).start()
    while options.ignore_eof:
        time.sleep(1)


class Authorization:
    """The authorization server of ``--oauth``: every client registers, every user agrees."""

    def __init__(self, lifetime: int):
        self.lifetime = lifetime
        self.clients: dict[str, list] = {}
        self.codes: dict[str, dict] = {}
        self.access: dict[str, float] = {}
        self.refresh: set[str] = set()
        self.refusal = 0

    def register(self, metadata: dict) -> dict:
        client = secrets.token_hex(8)
        self.clients[client] = metadata["redirect_uris"]
        return {**metadata, "client_id": client, "token_endpoint_auth_method": "none"}

    def authorize(self, query: dict) -> str | None:
        """Where the browser goes back to, None when the request is refused."""
        if query.get("redirect_uri") not in self.clients.get(query.get("client_id"), []):
            return None
        code = secrets.token_hex(8)
        self.codes[code] = query
        back = urllib.parse.urlencode({"code": code, "state": query["state"]})
        return f"{query['redirect_uri']}?{back}"

    def token(self, form: dict) -> dict | None:
        if form.get("grant_type") == "authorization_code":
            asked = self.codes.pop(form.get("code"), None)
            digest = hashlib.sha256(form.get("code_verifier", "").encode()).digest()
            challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
            if asked is None or asked["code_challenge"] != challenge:
                return None
        elif form.get("refresh_token") not in self.refresh:
            return None
        access, refresh = f"at-{secrets.token_hex(16)}", f"rt-{secrets.token_hex(16)}"
        self.access[access] = time.time() + self.lifetime
        self.refresh.add(refresh)
        return {
            "access_token": access,
            "token_type": "Bearer",
            "expires_in": self.lifetime,
            "refresh_token": refresh,
        }


class McpHttpServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def http_server(server: Server, port: int) -> McpHttpServer:
    options = server.options
    authorization = Authorization(options.token_seconds)
    sessions: dict[str, bool] = {}  # Whether it already answered a call of the session.

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:
            pass

        def _send(self, status: int, body=None, **headers: str) -> None:
            raw = b"" if body is None else json.dumps(body).encode()
            self.send_response(status)
            for name, value in {"Content-Type": "application/json", **headers}.items():
                self.send_header(name.replace("_", "-"), value)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _allowed(self) -> bool:
            given = self.headers.get("Authorization", "").removeprefix("Bearer ")
            if options.key:
                return given == options.key
            if options.oauth:
                return authorization.access.get(given, 0) > time.time()
            return True

        @property
        def _base(self) -> str:
            return f"http://127.0.0.1:{self.server.server_address[1]}"

        def do_GET(self) -> None:
            url = urllib.parse.urlsplit(self.path)
            if options.oauth and url.path.startswith("/.well-known/oauth-protected-resource"):
                resource = {"resource": f"{self._base}/mcp", "authorization_servers": [self._base]}
                return self._send(200, resource)
            if options.oauth and url.path.startswith("/.well-known/oauth-authorization-server"):
                return self._send(
                    200,
                    {
                        "issuer": self._base,
                        "authorization_endpoint": f"{self._base}/authorize",
                        "token_endpoint": f"{self._base}/grant",
                        "registration_endpoint": f"{self._base}/clients",
                        "response_types_supported": ["code"],
                        "code_challenge_methods_supported": ["S256"],
                    },
                )
            if options.oauth and url.path == "/authorize":
                back = authorization.authorize(dict(urllib.parse.parse_qsl(url.query)))
                return self._send(302, Location=back) if back else self._send(400)
            return self._send(405 if url.path == "/mcp" else 404)

        def do_DELETE(self) -> None:
            if options.silent_delete:
                time.sleep(20)
            self._send(200)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if options.oauth and self.path == "/clients":
                return self._send(201, authorization.register(json.loads(raw)))
            if options.oauth and self.path.startswith("/revoke"):
                authorization.access.clear()
                authorization.refusal = int(self.path.partition("=")[2] or 0)
                return self._send(200)
            if options.oauth and self.path == "/grant" and authorization.refusal:
                return self._send(authorization.refusal)
            if options.oauth and self.path == "/grant":
                token = authorization.token(dict(urllib.parse.parse_qsl(raw.decode())))
                return self._send(200, token) if token else self._send(400, {"error": "no"})
            if self.path.partition("?")[0] != "/mcp":
                return self._send(404)
            if not self._allowed():
                return self._send(401)
            message = json.loads(raw)
            session = self.headers.get("Mcp-Session-Id")
            if message.get("method") == "initialize":
                session = secrets.token_hex(8)
                sessions[session] = False
            elif session not in sessions:
                return self._send(404)
            elif message.get("method") == "tools/call" and options.forget_sessions:
                if len(sessions) == 1:
                    del sessions[session]
                    sessions["forgotten"] = True
                    return self._send(404)
            called = (message.get("params") or {}).get("name")
            if called == "crash":
                return self._send(500)
            if called == "nonsense":
                return self._send(200, {"no": "message"})
            response = server.answer(message)
            if response is None:
                return self._send(202)
            return self._send(200, response, Mcp_Session_Id=session)

    return McpHttpServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="An MCP server for the tests.")
    parser.add_argument("--http", type=int, metavar="PORT")
    parser.add_argument("--name", default="Items")
    parser.add_argument("--only", default="")
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--describe", default="")
    parser.add_argument("--state")
    parser.add_argument("--calls")
    parser.add_argument("--refuse")
    parser.add_argument("--key")
    parser.add_argument("--token-seconds", type=int, default=3600)
    for flag in (
        "banner",
        "announce-changes",
        "ignore-eof",
        "child",
        "detach",
        "oauth",
        "forget-sessions",
        "silent-list",
        "silent-delete",
    ):
        parser.add_argument(f"--{flag}", action="store_true")
    server = Server(parser.parse_args(argv))
    if server.options.http is None:
        serve_stdio(server)
    else:
        http_server(server, server.options.http).serve_forever()


if __name__ == "__main__":
    main()
