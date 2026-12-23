"""A stand-in for `llama-server`, for the sentinel's unit test.

    python fake_llama_server.py <calls.jsonl> <llama-server argv...>

It reads `--port` and `--api-key` from the argv the session builds, answers
`GET /health` without a key and `POST /v1/chat/completions` with it (401
otherwise), appends every request body to <calls.jsonl>, and always answers
"Paris." -- a deterministic server, as llama-server is at temperature 0
without its prompt cache.
"""

import json
import socketserver
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Server(ThreadingHTTPServer):
    def server_bind(self):
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main(argv):
    calls, rest = argv[0], argv[1:]
    port = int(rest[rest.index("--port") + 1])
    key = rest[rest.index("--api-key") + 1]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok"})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.headers.get("Authorization") != f"Bearer {key}":
                return self._send(401, {"error": "unauthorized"})
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with open(calls, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(body) + "\n")
            return self._send(200, {"choices": [{"message": {"content": "Paris."}}]})

    _Server(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main(sys.argv[1:])
