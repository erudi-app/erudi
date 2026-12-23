"""A local stand-in for the Hugging Face file endpoint the pinned download reads
(`<hub>/<repo>/resolve/<revision>/<file>`, and the metadata `api/models/...`
answered as a file), for the session's unit tests: no
test ever reaches the network.

`failures` makes the next N requests answer `status` (503 by default);
`truncate` sends half the body under the full Content-Length, which a client
reads as a connection cut mid-transfer.
"""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler

from tests._helpers import LoopbackThreadingHTTPServer


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHub:
    def __init__(self, files: dict[str, bytes]):
        # key: "<repo>/resolve/<revision>/<name>"
        self.files = dict(files)
        self.requests: list[str] = []
        self.failures = 0
        self.status = 503
        self.truncate = False
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_HEAD(self):
                self.do_GET(head=True)

            def do_GET(self, head=False):
                path = self.path.lstrip("/")
                hub.requests.append(path)
                if hub.failures:
                    hub.failures -= 1
                    self.send_response(hub.status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = hub.files.get(path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if not head:
                    self.wfile.write(data[: len(data) // 2] if hub.truncate else data)

        self._server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
