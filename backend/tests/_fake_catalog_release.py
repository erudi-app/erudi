"""A local stand-in for GitHub, as the catalog's publication uses it: the release `catalog`
over HTTP (its API, its uploads, its public downloads), and a throwaway signing key."""

import importlib.util
import json
import re
import sys
import threading
import urllib.parse
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests._helpers import LoopbackThreadingHTTPServer

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
REPO = "erudi-app/erudi"
RELEASE_ID = 7
CUT = -1  # a whole length announced, half of it sent


def load_script(relative: str):
    """A script of the repository as a module; one name, one module, as when it is run."""
    name = Path(relative).stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class Key:
    def __init__(self):
        self._private = Ed25519PrivateKey.generate()

    @property
    def public(self) -> str:
        return load_script("dev/catalog_key.py").public_key(self._private)

    @property
    def pem(self) -> str:
        return self._private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode("ascii")

    def sign(self, data: bytes) -> bytes:
        return self._private.sign(data)


class FakeGitHub:
    def __init__(self, url: str):
        self.url = url
        self.release = {
            "id": RELEASE_ID,
            "tag_name": "catalog",
            "draft": False,
            "prerelease": True,
            "upload_url": f"{url}/uploads/{RELEASE_ID}/assets{{?name,label}}",
            "assets": [],
        }
        self.others = [{"id": 1, "tag_name": "v1.5.1", "draft": False, "assets": []}]
        self.latest = "v1.5.1"
        self.content: dict = {}  # asset id -> bytes
        self.writes: list = []  # ("upload" | "delete", asset name)
        # (method, asset name) -> how many times GitHub answers 502 to it from now on.
        self.failures: Counter = Counter()
        self.cut_uploads: set = set()  # names whose failing upload leaves a broken asset
        self.corrupt: set = set()  # names stored with other bytes than those sent
        self.cut_downloads: Counter = Counter()  # name -> public answers cut short
        self.on_write = lambda kind, name: None  # called after each write
        self.runs: dict = {1: "2020-01-01T00:00:00Z"}  # run id -> when it was first started
        self.hidden: set = set()  # names the public address does not serve
        self._next_id = 100

    @property
    def names(self) -> list:
        return sorted(a["name"] for a in self.release["assets"])

    def asset(self, name: str) -> bytes:
        (found,) = [a for a in self.release["assets"] if a["name"] == name]
        return self.content[found["id"]]

    def store(self, name: str, data: bytes, state: str = "uploaded") -> None:
        self._next_id += 1
        asset = {"id": self._next_id, "name": name, "size": len(data), "state": state}
        self.release["assets"].append(asset)
        self.content[self._next_id] = data

    def remove(self, name: str) -> None:
        self.release["assets"] = [a for a in self.release["assets"] if a["name"] != name]

    # ------------------------------------------------------------ requests

    def _fails(self, method: str, name: str) -> bool:
        if self.failures[(method, name)] <= 0:
            return False
        self.failures[(method, name)] -= 1
        return True

    def answer(self, method: str, target: str, body: bytes) -> tuple:
        parts = urllib.parse.urlsplit(target)
        path, query = parts.path, dict(urllib.parse.parse_qsl(parts.query))
        api = f"/repos/{REPO}/releases"
        if method == "GET" and path == api:
            listed = [self.release, *self.others] if self.release else self.others
            return 200, listed if query["page"] == "1" else []
        if method == "GET" and path == f"{api}/latest":
            return (200, {"tag_name": self.latest}) if self.latest else (404, {})
        if method == "GET" and path == f"{api}/{RELEASE_ID}":
            return 200, self.release
        if match := re.fullmatch(rf"/repos/{REPO}/actions/runs/(\d+)", path):
            return 200, {"created_at": self.runs[int(match.group(1))]}
        if match := re.fullmatch(re.escape(api) + r"/assets/(\d+)", path):
            (asset,) = [a for a in self.release["assets"] if a["id"] == int(match.group(1))]
            if self._fails(method, asset["name"]):
                return 502, {}
            if method == "GET":
                return 200, self.content[asset["id"]]
            if method == "PATCH":
                name = json.loads(body)["name"]
                if name in self.names:
                    return 422, {"errors": [{"code": "already_exists"}]}
                self.writes.append(("rename", name))
                asset["name"] = name
                return 200, asset
            self.writes.append(("delete", asset["name"]))
            self.remove(asset["name"])
            self.on_write("delete", asset["name"])
            return 204, b""
        if method == "POST" and path == f"/uploads/{RELEASE_ID}/assets":
            name = query["name"]
            if name in self.names:
                return 422, {"errors": [{"code": "already_exists"}]}
            if self._fails(method, name):
                if name in self.cut_uploads:
                    self.store(name, body[: len(body) // 2], state="starter")
                return 502, {}
            self.writes.append(("upload", name))
            self.store(name, bytes(len(body)) if name in self.corrupt else body)
            self.on_write("upload", name)
            return 201, {}
        if method == "GET" and path.startswith(f"/{REPO}/releases/download/catalog/"):
            name = path.rsplit("/", 1)[1]
            if name in self.names and name not in self.hidden:
                if self.cut_downloads[name] > 0:
                    self.cut_downloads[name] -= 1
                    return CUT, self.asset(name)
                return 200, self.asset(name)
        return 404, {}


@contextmanager
def fake_github():
    class Handler(BaseHTTPRequestHandler):
        def _serve(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, content = github.answer(self.command, self.path, body)
            data = content if isinstance(content, bytes) else json.dumps(content).encode()
            self.send_response(200 if status == CUT else status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[: len(data) // 2] if status == CUT else data)
            self.close_connection = status == CUT

        do_GET = do_POST = do_DELETE = do_PATCH = _serve

        def log_message(self, *_args):
            """The test reads `writes`, not a log."""

    server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
    github = FakeGitHub(f"http://127.0.0.1:{server.server_address[1]}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield github
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
